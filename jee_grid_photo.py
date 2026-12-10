"""Align the printed 15-row OMR grid in an upright or rotated phone photo."""
import cv2
import numpy as np

from jee_omr import BubbleReading, LETTERS

GRID_WIDTH, GRID_HEIGHT = 850, 960
ERROR = "This image does not contain the complete 15-question OMR bubble grid."


def grid_lines(masks, horizontal):
    height, width = masks[0].shape
    length = width if horizontal else height
    edge = height if horizontal else width
    kernel = np.ones((1, 26) if horizontal else (26, 1), np.uint8)
    candidates = []
    for mask in masks:
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        lines = cv2.HoughLinesP(opened, 1, np.pi/360, 55, minLineLength=int(length*.36), maxLineGap=45)
        if lines is None:
            continue
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            start, end, first, last = (x1, x2, y1, y2) if horizontal else (y1, y2, x1, x2)
            if abs(last-first) >= .18*abs(end-start):
                continue
            slope = (last-first)/(end-start)
            offset = first-slope*start
            middle = slope*length/2+offset
            if edge*.05 <= middle <= edge*.95:
                candidates.append((middle, abs(end-start), slope, offset))
    groups = []
    for candidate in sorted(candidates):
        if not groups or candidate[0]-groups[-1][0][0] > 7:
            groups.append([])
        groups[-1].append(candidate)
    return [max(group, key=lambda line: line[1])[2:] for group in groups]


def crossing(horizontal, vertical):
    m, b = horizontal
    n, c = vertical
    y = (m*c + b)/(1 - m*n)
    return n*y + c, y


def align_grid(page):
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    masks = [
        cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, contrast)
        for contrast in (5, 12)
    ]
    rows = grid_lines(masks, True)
    cols = grid_lines(masks, False)
    if len(rows) != 17 or len(cols) != 6:
        raise ValueError(ERROR)
    corners = np.float32([crossing(rows[y], cols[x]) for y, x in [(0, 0), (0, -1), (-1, 0), (-1, -1)]])
    target = np.float32([[0, 0], [GRID_WIDTH-1, 0], [0, GRID_HEIGHT-1], [GRID_WIDTH-1, GRID_HEIGHT-1]])
    transform = cv2.getPerspectiveTransform(corners, target)
    grid = cv2.warpPerspective(page, transform, (GRID_WIDTH, GRID_HEIGHT))
    intersections = np.float32([crossing(row, col) for row in rows for col in cols])
    points = cv2.perspectiveTransform(intersections.reshape(-1, 1, 2), transform).reshape(17, 6, 2)
    x_lines = points[:, :, 0].mean(axis=0)
    y_lines = points[:, :, 1].mean(axis=1)
    widths = np.diff(x_lines)
    heights = np.diff(y_lines)
    # The narrower question-number column is printed on the left.
    if not .78 <= widths[0] / np.median(widths[1:]) <= .94:
        raise ValueError(ERROR)
    if np.max(np.abs(widths[1:] / np.median(widths[1:]) - 1)) > .10:
        raise ValueError(ERROR)
    if np.max(np.abs(heights / np.median(heights) - 1)) > .14:
        raise ValueError(ERROR)
    if np.max(np.abs(points[:, :, 0] - x_lines)) > 10 or np.max(np.abs(points[:, :, 1] - y_lines[:, None])) > 10:
        raise ValueError(ERROR)
    return grid, x_lines, y_lines


def read_grid(grid, x_lines, y_lines):
    yy, xx = np.ogrid[-21:22, -21:22]
    distance = xx**2 + yy**2
    core = distance <= 8**2
    rim = (distance >= 9**2) & (distance <= 17**2)
    paper = (distance >= 18**2) & (distance <= 21**2)
    gray = cv2.cvtColor(grid, cv2.COLOR_BGR2GRAY)
    x_centers = np.rint((x_lines[1:-1] + x_lines[2:]) / 2).astype(int)
    readings = {}
    visible_rims = 0
    for question, (top, bottom) in enumerate(zip(y_lines[1:], y_lines[2:]), 1):
        y = round((top + bottom) / 2)
        fills = []
        for x in x_centers:
            tile = gray[y-21:y+22, x-21:x+22]
            background = np.percentile(tile[paper], 75)
            darkness = np.clip(1 - tile / max(background, 1), 0, 1)
            visible_rims += np.count_nonzero(darkness[rim] > .16) >= 12
            fills.append(float(np.mean(darkness[core])))
        strong = [letter for letter, fill in zip(LETTERS, fills) if fill >= .28]
        possible = [letter for letter, fill in zip(LETTERS, fills) if fill >= .10]
        suggestion = strong[0] if len(strong) == 1 else ""
        reason = ""
        if len(possible) > 1:
            reason = f"Multiple marks ({', '.join(possible)})"
        elif not possible:
            reason = "Blank bubble row"
        elif not strong:
            reason = f"Light or off-center mark ({possible[0]})"
        readings[question] = BubbleReading(suggestion, reason, (0, round(top), GRID_WIDTH, round(bottom)), tuple(fills))
    if visible_rims < 55:
        raise ValueError(ERROR)
    return readings


def read_printed_photo(data):
    page = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if page is None or min(page.shape[:2]) < 450:
        raise ValueError(ERROR)
    if max(page.shape[:2]) != 1600:
        scale = 1600 / max(page.shape[:2])
        page = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rotations = (
        (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE)
        if page.shape[1] > page.shape[0]
        else (None, cv2.ROTATE_180)
    )
    for rotation in rotations:
        try:
            aligned, columns, rows = align_grid(page if rotation is None else cv2.rotate(page, rotation))
            return aligned, read_grid(aligned, columns, rows)
        except ValueError:
            continue
    raise ValueError(ERROR)

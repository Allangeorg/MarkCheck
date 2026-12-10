"""Read the pictured JEE practice layout. All coordinates are in its 1060×1484 frame."""
from dataclasses import dataclass

import cv2
import numpy as np

WIDTH, HEIGHT = 1060, 1484
LETTERS = "ABCD"
TRACK_COUNT = 92
TRACK_TOP, TRACK_BOTTOM = 18, 1465.5
BUBBLE_X = (119, 148, 176, 204)
SECTIONS = (
    (1, (257, 353, 449, 545), (237, 201, 997, 622)),
    (31, (687, 783, 878, 973), (237, 631, 997, 1051)),
    (61, (1115, 1211, 1307, 1402), (237, 1060, 997, 1480)),
)
QUESTIONS = tuple(first + index for first, _, _ in SECTIONS for index in range(20))
ROLL_NUMBER_GRID = (641, 4, 772, 190)
ALIGNMENT_ERROR = (
    "This image could not be aligned to the JEE Practice OMR layout. "
    "Upload an upright, flat image of this practice sheet with both timing tracks "
    "and all three parts fully visible."
)


@dataclass(frozen=True)
class BubbleReading:
    suggestion: str
    reason: str
    crop: tuple[int, int, int, int]
    fills: tuple[float, ...]


def find_track(candidates):
    """Find a column of timing marks among stray components near the edge."""
    if len(candidates) < TRACK_COUNT:
        raise ValueError(ALIGNMENT_ERROR)
    points = np.asarray(candidates, dtype=np.float32)
    points = points[np.argsort(points[:, 1])]
    # Test lines between marks near opposite ends of the candidate column.
    end_count = 10
    best = np.empty((0, 2), dtype=np.float32)
    for top in points[:end_count]:
        for bottom in points[-end_count:]:
            distance = bottom[1] - top[1]
            if distance < HEIGHT * .55:
                continue
            line_x = top[0] + (bottom[0] - top[0]) * (points[:, 1] - top[1]) / distance
            hits = points[np.abs(points[:, 0] - line_x) <= 3]
            if len(hits) > len(best):
                best = hits
    if len(best) != TRACK_COUNT:
        raise ValueError(ALIGNMENT_ERROR)
    return best


def timing_tracks(gray):
    threshold = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 27,
    )
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    width = gray.shape[1]
    left, right = [], []
    for contour in contours:
        edge_x, edge_y, mark_width, mark_height = cv2.boundingRect(contour)
        if edge_x == 0 or edge_y == 0 or edge_x + mark_width == width or edge_y + mark_height == gray.shape[0]:
            continue
        (x, y), dimensions, _ = cv2.minAreaRect(contour)
        long_side, short_side = sorted(dimensions, reverse=True)
        if not (3 <= short_side <= 16 and 11 <= long_side <= 40):
            continue
        if not 1.65 <= long_side / short_side <= 5 or cv2.contourArea(contour) < .70 * long_side * short_side:
            continue
        if x < width * .22:
            left.append((x, y))
        elif x > width * .78:
            right.append((x, y))
    return find_track(left), find_track(right)


def verify_layout(aligned):
    """Verify the printed part dividers and the rule beside the A–D bubbles."""
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    for _, group_rows, numeric_crop in SECTIONS:
        top = numeric_crop[1]
        for y in (top, group_rows[0] - 15):
            band = gray[y-4:y+5, 67:224].astype(np.int16)
            if np.mean(np.percentile(band, 80, axis=0) - band.min(axis=0) > 16) < .75:
                raise ValueError(ALIGNMENT_ERROR)
        # Leave out the top and bottom borders when testing the vertical rule.
        band = gray[group_rows[0]-8:group_rows[-1]+67, 92:101].astype(np.int16)
        if np.mean(np.percentile(band, 80, axis=1) - band.min(axis=1) > 16) < .75:
            raise ValueError(ALIGNMENT_ERROR)


def align_sheet(data):
    if not data:
        raise ValueError("This image could not be read. Upload a valid PNG or JPEG.")
    try:
        page = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError("This image could not be read. Upload a valid PNG or JPEG.") from error
    if page is None:
        raise ValueError("This image could not be read. Upload a valid PNG or JPEG.")
    height, width = page.shape[:2]
    ratio = width / height
    if width < 480 or height < 700 or not .53 <= ratio <= .94:
        raise ValueError(ALIGNMENT_ERROR)

    work_width = round(ratio * HEIGHT)
    working = cv2.resize(
        page, (work_width, HEIGHT), interpolation=cv2.INTER_AREA if height >= HEIGHT else cv2.INTER_LINEAR,
    )
    left, right = timing_tracks(cv2.cvtColor(working, cv2.COLOR_BGR2GRAY))
    source = np.concatenate((left, right))
    y = np.linspace(TRACK_TOP, TRACK_BOTTOM, TRACK_COUNT, dtype=np.float32)
    target = np.column_stack((np.repeat((36.3, 1022.5), TRACK_COUNT), np.tile(y, 2))).astype(np.float32)
    transform, _ = cv2.findHomography(source, target)
    if transform is None:
        raise ValueError(ALIGNMENT_ERROR)
    projected = cv2.perspectiveTransform(source.reshape(-1, 1, 2), transform).reshape(-1, 2)
    residual = np.linalg.norm(projected - target, axis=1)
    if not np.isfinite(residual).all() or np.max(residual) > 4 or np.median(residual) > 1.5:
        raise ValueError(ALIGNMENT_ERROR)
    aligned = cv2.warpPerspective(working, transform, (WIDTH, HEIGHT), borderValue=(255, 255, 255))
    verify_layout(aligned)
    # The faint-mark thresholds are calibrated against the template's pink ink.
    rule = aligned[251:614, 92:101].astype(np.int16)
    if np.percentile(rule[:, :, 2] - rule[:, :, 1], 90) < 14:
        raise ValueError(
            "Upload a color image of the JEE Practice OMR sheet so the scanner "
            "can distinguish dark marks from the pink printed rings."
        )
    return aligned


def read_bubbles(aligned):
    yy, xx = np.ogrid[-7:8, -10:11]
    center = xx**2 + yy**2 <= 6**2
    background = (np.abs(xx) >= 9) & (np.abs(yy) <= 4)
    # The red channel makes the pink printed rings lighter while retaining dark ink.
    ink_channel = aligned[:, :, 2]
    readings = {}
    for first, groups, _ in SECTIONS:
        rows = (start + step * 16 for start in groups for step in range(5))
        for number, y in enumerate(rows, first):
            fills = []
            for x in BUBBLE_X:
                bubble = ink_channel[y-7:y+8, x-10:x+11]
                paper = np.percentile(bubble[background], 80)
                darkness = 1 - bubble[center] / max(paper, 1)
                fills.append(float(np.mean(np.clip((darkness - .10) / .90, 0, 1))))
            strong = [letter for letter, fill in zip(LETTERS, fills) if fill >= .30]
            # Allow faint marks through while discounting a little shared print noise.
            light_threshold = np.clip(min(fills) + .025, .04, .055)
            possible = [letter for letter, fill in zip(LETTERS, fills) if fill >= light_threshold]
            suggestion = strong[0] if len(strong) == 1 else ""
            if len(possible) > 1:
                reason = f"Multiple marks ({', '.join(possible)})"
            elif not possible:
                reason = "Blank bubble row"
            elif not strong:
                reason = f"Light or off-center mark ({possible[0]})"
            else:
                reason = ""
            readings[number] = BubbleReading(suggestion, reason, (67, y-8, 215, y+8), tuple(fills))
    return readings

"""Read the fixed ten-question table on the JEE practice packet's response page."""
import cv2
import numpy as np

from jee_omr import BubbleReading, LETTERS

WIDTH, HEIGHT = 1273, 1800
VERTICAL_RULES = (110, 292, 489, 686, 883, 1080)
HORIZONTAL_RULES = tuple(round(244.2 + 90.91 * i) for i in range(12))
BUBBLE_RADIUS = 18
CORE_RADIUS = 12


def read_response_page(data):
    page = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if page is None or abs(page.shape[1] / page.shape[0] - WIDTH / HEIGHT) > .04:
        raise ValueError("This image does not match the 10-question JEE response page.")
    page = cv2.resize(page, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    error = "This image does not match the 10-question JEE response page."

    # Every table divider must span its expected row or column.
    for x in VERTICAL_RULES:
        stripe = gray[260:1240, x-5:x+6]
        if np.mean(np.min(stripe, axis=1) < 160) < .90:
            raise ValueError(error)
    for y in HORIZONTAL_RULES:
        stripe = gray[y-5:y+6, 130:1060]
        if np.mean(np.min(stripe, axis=0) < 160) < .90:
            raise ValueError(error)

    yy, xx = np.ogrid[-22:23, -22:23]
    distance = xx**2 + yy**2
    core = distance <= CORE_RADIUS**2
    rim = (distance >= (BUBBLE_RADIUS - 2)**2) & (distance <= (BUBBLE_RADIUS + 2)**2)
    x_centers = [(left + right) // 2 for left, right in zip(VERTICAL_RULES[1:], VERTICAL_RULES[2:])]
    readings = {}
    for number, (top, bottom) in enumerate(zip(HORIZONTAL_RULES[1:], HORIZONTAL_RULES[2:]), 1):
        y = (top + bottom) // 2
        fills = []
        for x in x_centers:
            tile = gray[y-22:y+23, x-22:x+23]
            if np.mean(tile[rim] < 190) < .12:
                raise ValueError(error)
            fills.append(float(np.mean((255 - tile[core]) / 255)))
        strong = [letter for letter, fill in zip(LETTERS, fills) if fill >= .35]
        possible = [letter for letter, fill in zip(LETTERS, fills) if fill >= .08]
        suggestion = strong[0] if len(strong) == 1 else ""
        if len(possible) > 1:
            reason = f"Multiple marks ({', '.join(possible)})"
        elif not possible:
            reason = "Blank bubble row"
        elif not strong:
            reason = f"Light or off-center mark ({possible[0]})"
        else:
            reason = ""
        readings[number] = BubbleReading(suggestion, reason, (110, top, 1081, bottom+1), tuple(fills))
    return page, readings

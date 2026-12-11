"""Piece detection, board state and motion detection on the warped board."""

import cv2
import numpy as np

from reacher.tictactoe import config

_COLOR_RANGES = {"red": config.RED_HSV_RANGES, "blue": config.BLUE_HSV_RANGES}
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Label for each piece color: red = human, blue = robot.
_LABELS = {"red": "H", "blue": "R"}
_DRAW_BGR = {"H": (0, 0, 255), "R": (255, 0, 0)}


def color_mask(hsv_img, color):
    """Binary mask (uint8, 0/255) of pixels matching "red" or "blue".

    All HSV ranges for the color are OR-ed together, then a morphological
    open (removes speckles) and close (fills small holes) is applied.
    """
    mask = np.zeros(hsv_img.shape[:2], np.uint8)
    for lower, upper in _COLOR_RANGES[color]:
        mask |= cv2.inRange(hsv_img, np.array(lower), np.array(upper))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL)
    return mask


def _cell_inner_box(row, col, size):
    """(x0, y0, x1, y1) of the central CELL_INNER_FRACTION of a cell."""
    cell = size / 3
    margin = cell * (1 - config.CELL_INNER_FRACTION) / 2
    x0, y0 = col * cell + margin, row * cell + margin
    x1, y1 = (col + 1) * cell - margin, (row + 1) * cell - margin
    return int(x0), int(y0), int(x1), int(y1)


def get_board_state(warped):
    """Read the 3x3 board from a top-down image.

    Returns a 3x3 list with 'H' (red piece), 'R' (blue piece) or None.
    A cell is occupied when more than OCCUPIED_THRESHOLD of its inner
    region matches a color; if both colors do, the larger one wins.
    """
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    masks = {color: color_mask(hsv, color) for color in _COLOR_RANGES}
    size = warped.shape[0]
    state = [[None] * 3 for _ in range(3)]
    for r in range(3):
        for c in range(3):
            x0, y0, x1, y1 = _cell_inner_box(r, c, size)
            best, best_frac = None, config.OCCUPIED_THRESHOLD
            for color, mask in masks.items():
                frac = np.count_nonzero(mask[y0:y1, x0:x1]) / mask[y0:y1, x0:x1].size
                if frac > best_frac:
                    best, best_frac = _LABELS[color], frac
            state[r][c] = best
    return state


class StabilityChecker:
    """Tells when the scene has stopped moving (e.g. a hand left the board)."""

    def __init__(self):
        self.prev = None
        self.still_count = 0
        self.last_diff = 0.0

    def update(self, frame):
        """Feed a new BGR frame; returns the mean abs diff to the last one."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        if self.prev is not None and self.prev.shape == gray.shape:
            self.last_diff = float(cv2.absdiff(gray, self.prev).mean())
            if self.last_diff < config.STABLE_DIFF_THRESHOLD:
                self.still_count += 1
            else:
                self.still_count = 0
        self.prev = gray
        return self.last_diff

    def is_stable(self):
        """True after STABLE_FRAMES consecutive still frames."""
        return self.still_count >= config.STABLE_FRAMES


def draw_debug(warped, state):
    """Return a copy of the warped board with grid, cell labels and pieces."""
    out = warped.copy()
    size = out.shape[0]
    cell = size / 3
    for i in range(1, 3):
        p = int(i * cell)
        cv2.line(out, (p, 0), (p, size), (0, 255, 0), 2)
        cv2.line(out, (0, p), (size, p), (0, 255, 0), 2)
    for r in range(3):
        for c in range(3):
            x0, y0, x1, y1 = _cell_inner_box(r, c, size)
            cv2.putText(out, f"{r},{c}", (int(c * cell) + 5, int(r * cell) + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            piece = state[r][c]
            if piece is None:
                cv2.rectangle(out, (x0, y0), (x1, y1), (200, 200, 200), 1)
            else:
                color = _DRAW_BGR[piece]
                cv2.rectangle(out, (x0, y0), (x1, y1), color, 3)
                cv2.putText(out, piece, (x0 + 10, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    return out

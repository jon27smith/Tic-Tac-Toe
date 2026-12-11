"""Find the tic-tac-toe board in camera frames from its black "#" grid lines.

How the board is found:
  1. A mask marks the grid lines: pixels darker than their surroundings
     that are not colorful (so blue/pink pieces are ignored).
  2. White regions fully enclosed by line pixels are candidate cells. The
     center cell is the one cell that is always enclosed, whether or not
     the board has an outer border.
  3. Around each 4-sided candidate the image is straightened and each of
     the 4 grid lines is traced outward, past the cell, to where it ends.
     A real center cell has all 4 lines running on past it on both sides.
  4. A homography is fitted to the 4 line crossings plus each line end
     that sits where a board edge should be (lines that run on into a
     frame or tray wall are not used). The board corners are where it
     puts (0,0), (1,0), (1,1), (0,1).
"""

import time

import cv2
import numpy as np

from reacher.tictactoe import config

# Where each board corner lands in the top-down image.
_S = config.WARP_SIZE - 1
_WARP_TARGETS = np.float32([(0, 0), (_S, 0), (_S, _S), (0, _S)])

# Check image: the candidate center cell is mapped to [2C, 3C] in a 5C x 5C
# image, so the board (about [C, 4C]) fits with a margin.
_C = 100
_BAND = 15  # px either side of a traced line's current center
_MAX_GAP = 12  # px of missing line before a trace stops


def order_corners(pts):
    """Sort 4 image points into TL, TR, BR, BL order (as seen on screen)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def line_mask(frame):
    """uint8 mask, 255 where a pixel looks like black ink."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    block = int(frame.shape[0] * config.THRESH_BLOCK_FRAC) | 1
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, block, config.THRESH_C)
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
    mask[sat > config.LINE_MAX_SATURATION] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _trace(view, x_start, y_start, step):
    """Follow a roughly vertical line in `view` from (x_start, y_start).

    Moves one row at a time in direction step (+1 down, -1 up), tracking
    the line's center within +-_BAND px. Stops after _MAX_GAP rows with no
    line pixels. Returns (list of (x, y) centers, last row with a pixel).
    """
    h, w = view.shape
    x, y, gap, last, samples = float(x_start), y_start, 0, None, []
    while 0 <= y < h and gap <= _MAX_GAP:
        lo, hi = max(0, int(x) - _BAND), min(w, int(x) + _BAND + 1)
        cols = np.nonzero(view[y, lo:hi])[0]
        if cols.size:
            if cols.size < hi - lo:  # a full-band row is a crossing line
                x = 0.7 * x + 0.3 * (lo + cols.mean())
            samples.append((x, y))
            last, gap = y, 0
        else:
            gap += 1
        y += step
    return samples, last


def _intersect(l1, l2):
    """Intersection of two lines given as (vx, vy, x0, y0)."""
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]])
    t = np.linalg.solve(A, [x2 - x1, y2 - y1])
    return np.array([x1 + t[0] * vx1, y1 + t[0] * vy1])


def _project(line, p):
    vx, vy, x0, y0 = line
    t = (p[0] - x0) * vx + (p[1] - y0) * vy
    return np.array([x0 + t * vx, y0 + t * vy])


def _fit_board(mask, quad):
    """Trace the grid around a candidate center cell.

    Returns (fit error in cells, board corners in image px) or None if the
    lines around the cell do not look like a tic-tac-toe grid.
    """
    cell = np.float32([(2 * _C, 2 * _C), (3 * _C, 2 * _C), (3 * _C, 3 * _C), (2 * _C, 3 * _C)])
    H = cv2.getPerspectiveTransform(quad, cell)
    H_inv = np.linalg.inv(H)
    view = cv2.warpPerspective(mask, H, (5 * _C, 5 * _C), flags=cv2.INTER_NEAREST)

    # Inside the cell there should be (almost) no line pixels.
    m = 15
    if np.count_nonzero(view[2 * _C + m:3 * _C - m, 2 * _C + m:3 * _C - m]) > 0.1 * (_C - 2 * m) ** 2:
        return None

    lines, ends = {}, {}
    for name, pos in (("v1", 2 * _C), ("v2", 3 * _C), ("h1", 2 * _C), ("h2", 3 * _C)):
        img = view if name[0] == "v" else view.T  # trace horizontals as verticals
        mid = int(2.5 * _C)
        up, top = _trace(img, pos, mid, -1)
        down, bottom = _trace(img, pos, mid + 1, +1)
        if top is None or bottom is None:
            return None
        # The line must run on past the center cell on both sides (it may
        # run further: into a frame, a tray wall or something next to the
        # board)...
        if not (2 * _C - top > 0.5 * _C and bottom - 3 * _C > 0.5 * _C):
            return None
        # ...and be solid along the way (not a scatter of specks).
        if len(up) + len(down) < 0.7 * (bottom - top):
            return None
        # Fit the line only on the part that can be on the board.
        pts = np.float32([p for p in up[::-1] + down if 0.6 * _C <= p[1] <= 4.4 * _C])
        x_end = (pts[0, 0], top), (pts[-1, 0], bottom)
        if name[0] == "h":  # back from the transposed view
            pts = pts[:, ::-1]
            x_end = tuple(e[::-1] for e in x_end)
        pts_img = cv2.perspectiveTransform(pts[None], H_inv)[0]
        lines[name] = cv2.fitLine(pts_img, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        e_img = cv2.perspectiveTransform(np.float32([x_end]), H_inv)[0]
        ends[name] = [_project(lines[name], e) for e in e_img]

    # The 4 line crossings fix the grid: board (u, v) in [0, 1] -> image px.
    src, dst = [], []
    for i, v in ((1, "v1"), (2, "v2")):
        for j, h in ((1, "h1"), (2, "h2")):
            src.append((i / 3, j / 3))
            dst.append(_intersect(lines[v], lines[h]))
    H_cross = cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))

    # A line end is used too if it lands near the board edge the crossings
    # predict (a line that runs on into something else is ignored there).
    for i, v in ((1, "v1"), (2, "v2")):
        for k, e in zip((0, 1), ends[v]):
            uv = cv2.perspectiveTransform(np.float32([[e]]), np.linalg.inv(H_cross))[0, 0]
            if abs(uv[1] - k) < 0.1:
                src.append((i / 3, k)); dst.append(e)
    for j, h in ((1, "h1"), (2, "h2")):
        for k, e in zip((0, 1), ends[h]):
            uv = cv2.perspectiveTransform(np.float32([[e]]), np.linalg.inv(H_cross))[0, 0]
            if abs(uv[0] - k) < 0.1:
                src.append((k, j / 3)); dst.append(e)
    src, dst = np.float32(src), np.float32(dst)
    board_H, _ = cv2.findHomography(src, dst, 0) if len(src) > 4 else (H_cross, None)
    if board_H is None:
        return None

    # Fit error, in cells: how well one homography explains all the points.
    back = cv2.perspectiveTransform(dst[None], np.linalg.inv(board_H))[0]
    err = float(np.max(np.linalg.norm(back - src, axis=1)) * 3)
    if err > 0.35:
        return None
    unit = np.float32([[(0, 0), (1, 0), (1, 1), (0, 1)]])
    return err, cv2.perspectiveTransform(unit, board_H)[0]


def find_board_corners(frame):
    """Return the 4 board corners (TL, TR, BR, BL image px) or None."""
    mask = line_mask(frame)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    frame_area = frame.shape[0] * frame.shape[1]
    best = None
    for cnt, (_, _, _, parent) in zip(contours, hierarchy[0]):
        if parent == -1:
            continue  # only holes (regions enclosed by line pixels)
        area = cv2.contourArea(cnt)
        if not (config.MIN_CELL_AREA_FRAC < area / frame_area < config.MAX_CELL_AREA_FRAC):
            continue
        hull = cv2.convexHull(cnt)
        if area < 0.8 * cv2.contourArea(hull):
            continue  # not convex enough to be a cell
        approx = cv2.approxPolyDP(hull, 0.05 * cv2.arcLength(hull, True), True)
        if len(approx) != 4:
            continue
        try:
            result = _fit_board(mask, order_corners(approx))
        except (np.linalg.LinAlgError, cv2.error, ValueError, IndexError):
            continue  # degenerate shape (e.g. a hand or the leg): not the board
        if result is not None and (best is None or result[0] < best[0]):
            best = result
    return None if best is None else order_corners(best[1])


class BoardCalibrator:
    """Locates the board and maps it to a top-down square.

    Call update(frame) every frame until `locked`. The board then stays
    locked (pieces and hands can hide the lines during a game) until
    reset() is called. set_corners() locks onto hand-picked corners.
    """

    def __init__(self):
        self.corners = None  # locked TL, TR, BR, BL image points
        self.homography = None  # raw image pixels -> warped board pixels
        self.candidate = None  # last detection, not locked yet
        self._candidate_since = 0.0

    @property
    def locked(self):
        return self.homography is not None

    def update(self, frame):
        """Look for the board; lock it once it holds still. Returns locked."""
        if self.locked:
            return True
        found = find_board_corners(frame)
        now = time.time()
        tol = config.LOCK_TOLERANCE * frame.shape[1]
        if found is None:
            self.candidate = None
        elif (self.candidate is None
              or np.max(np.linalg.norm(found - self.candidate, axis=1)) > tol):
            self.candidate, self._candidate_since = found, now
        else:
            self.candidate = found
            if now - self._candidate_since >= config.BOARD_LOCK_SECONDS:
                self.set_corners(found)
        return self.locked

    def set_corners(self, corners):
        """Lock onto 4 image points given in TL, TR, BR, BL order."""
        self.corners = np.float32(corners).reshape(4, 2)
        self.homography = cv2.getPerspectiveTransform(self.corners, _WARP_TARGETS)

    def reset(self):
        """Forget the board (forces a fresh search)."""
        self.corners = self.homography = self.candidate = None

    def warp(self, frame):
        """Return the WARP_SIZE x WARP_SIZE top-down board, or None."""
        if self.homography is None:
            return None
        return cv2.warpPerspective(
            frame, self.homography, (config.WARP_SIZE, config.WARP_SIZE))

    def draw(self, img):
        """Outline the locked board (green) or the candidate (yellow) on img."""
        pts, color = (self.corners, (0, 255, 0)) if self.locked else (self.candidate, (0, 255, 255))
        if pts is None:
            return
        cv2.polylines(img, [np.int32(pts)], True, color, 3)
        for name, p in zip(config.CORNER_NAMES, pts):
            cv2.circle(img, tuple(np.int32(p)), 8, color, -1)
            cv2.putText(img, name, tuple(np.int32(p) + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

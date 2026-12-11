"""Board localization from four ArUco corner markers."""

import cv2
import numpy as np

from reacher.tictactoe import config

# Where each board corner lands in the top-down image.
_S = config.WARP_SIZE - 1
_WARP_TARGETS = {"TL": (0, 0), "TR": (_S, 0), "BR": (_S, _S), "BL": (0, _S)}


class BoardCalibrator:
    """Finds the board in camera frames and maps it to a top-down square.

    Markers 0-3 sit on the TL/TR/BR/BL corners of the board (see config).
    The board corner is taken as each marker's inner corner, i.e. the
    corner pointing toward the board center.
    """

    def __init__(self):
        dictionary = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT)
        self.detector = cv2.aruco.ArucoDetector(
            dictionary, cv2.aruco.DetectorParameters())
        self.homography = None  # raw image pixels -> warped board pixels
        self.detections = {}  # last detect() result, handy for drawing

    @property
    def is_calibrated(self):
        return self.homography is not None

    def detect(self, frame):
        """Return {marker_id: (4, 2) float32 corner array} for board markers."""
        corners, ids, _ = self.detector.detectMarkers(frame)
        found = {}
        if ids is not None:
            for marker_id, c in zip(ids.flatten(), corners):
                if int(marker_id) in config.MARKER_CORNERS:
                    found[int(marker_id)] = c.reshape(4, 2)
        return found

    def update(self, frame):
        """Detect markers and refresh the homography if all 4 are visible.

        If any marker is missing, the last good homography is kept.
        Returns the number of board markers seen (0-4).
        """
        self.detections = self.detect(frame)
        if len(self.detections) == len(config.MARKER_CORNERS):
            board_center = np.mean(
                [c.mean(axis=0) for c in self.detections.values()], axis=0)
            src, dst = [], []
            for marker_id, c in self.detections.items():
                # Inner corner = the marker corner closest to the board center.
                inner = c[np.argmin(np.linalg.norm(c - board_center, axis=1))]
                src.append(inner)
                dst.append(_WARP_TARGETS[config.MARKER_CORNERS[marker_id]])
            self.homography = cv2.getPerspectiveTransform(
                np.float32(src), np.float32(dst))
        return len(self.detections)

    def reset(self):
        """Forget the cached homography (forces a fresh calibration)."""
        self.homography = None

    def warp(self, frame):
        """Return the WARP_SIZE x WARP_SIZE top-down board, or None."""
        if self.homography is None:
            return None
        return cv2.warpPerspective(
            frame, self.homography, (config.WARP_SIZE, config.WARP_SIZE))

    def pixel_to_board(self, u, v):
        """Map raw image pixel (u, v) to normalized board coords (x, y).

        (0, 0) is the TL corner and (1, 1) the BR corner. Returns None if
        not calibrated. Values outside 0-1 mean the pixel is off the board.
        """
        if self.homography is None:
            return None
        pt = cv2.perspectiveTransform(
            np.float32([[[u, v]]]), self.homography)[0, 0]
        return float(pt[0] / _S), float(pt[1] / _S)

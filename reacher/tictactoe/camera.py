"""Webcam wrapper."""

import sys

import cv2

from reacher.tictactoe import config


class Camera:
    """Opens a webcam and returns BGR frames.

    Usage:
        with Camera() as cam:
            frame = cam.read()
    """

    def __init__(self, index=config.CAMERA_INDEX,
                 width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT):
        # DirectShow opens much faster than MSMF on Windows and honors resolution.
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.index = index
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {index}. Check that no other app is "
                "using it, or try a different index (e.g. 1)."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    @property
    def resolution(self):
        """Actual (width, height) the camera is delivering."""
        return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self):
        """Return the next BGR frame, or raise RuntimeError if none arrives."""
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Camera {self.index} returned no frame "
                               "(disconnected or in use by another app?).")
        return frame

    def release(self):
        """Free the camera device."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()

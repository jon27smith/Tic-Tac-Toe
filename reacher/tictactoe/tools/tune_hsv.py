"""Tune HSV thresholds for piece colors with trackbars.

    python -m reacher.tictactoe.tools.tune_hsv [camera_index]

Hold a piece in view and move the sliders until only the piece is white in
the mask. Press p to print the range for config.py, q to quit.

Pink can wrap around hue 0, so it may need two ranges: one near H 140-179
and one near H 0-6. Paste them into PINK_HSV_RANGES (blue: BLUE_HSV_RANGES).
"""

import sys

import cv2
import numpy as np

from reacher.tictactoe import config
from reacher.tictactoe.camera import Camera

WINDOW = "HSV controls"
# Trackbar name -> (max value, start value)
TRACKBARS = {"H min": (179, 0), "S min": (255, 120), "V min": (255, 70),
             "H max": (179, 179), "S max": (255, 255), "V max": (255, 255)}


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else config.CAMERA_INDEX
    cv2.namedWindow(WINDOW)
    for name, (max_val, start) in TRACKBARS.items():
        cv2.createTrackbar(name, WINDOW, start, max_val, lambda _: None)

    with Camera(index) as cam:
        while True:
            frame = cam.read()
            v = {name: cv2.getTrackbarPos(name, WINDOW) for name in TRACKBARS}
            lower = (v["H min"], v["S min"], v["V min"])
            upper = (v["H max"], v["S max"], v["V max"])

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            result = cv2.bitwise_and(frame, frame, mask=mask)

            # Show the frame and the masked result side by side, half size.
            view = np.hstack([frame, result])
            view = cv2.resize(view, None, fx=0.5, fy=0.5)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("p"):
                print(f"    ({lower}, {upper}),")
            elif key == ord("q"):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

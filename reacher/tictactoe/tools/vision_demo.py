"""Full Stage 1 vision pipeline demo.

    python -m reacher.tictactoe.tools.vision_demo [camera_index]

Windows:
  "Camera": raw feed with detected markers and status.
  "Board":  top-down warped board with the grid and detected pieces.

The board state is printed whenever it changes while the scene is STABLE
(readings taken while a hand is moving over the board are unreliable).

Keys: q quit, c force recalibration, s save snapshot to snapshots/.
"""

import os
import sys
import time

import cv2
import numpy as np

from reacher.tictactoe import config
from reacher.tictactoe.calibration import BoardCalibrator
from reacher.tictactoe.camera import Camera
from reacher.tictactoe.vision import StabilityChecker, draw_debug, get_board_state

SNAPSHOT_DIR = "snapshots"


def format_state(state):
    """3x3 state as a printable grid, '.' for empty."""
    return "\n".join(" ".join(cell or "." for cell in row) for row in state)


def draw_markers(img, detections):
    """Outline each detected marker and label it with its corner name."""
    for marker_id, c in detections.items():
        cv2.polylines(img, [np.int32(c)], True, (0, 255, 0), 2)
        label = f"{config.MARKER_CORNERS[marker_id]} ({marker_id})"
        cv2.putText(img, label, tuple(np.int32(c[0])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else config.CAMERA_INDEX
    calib = BoardCalibrator()
    stability = StabilityChecker()
    last_printed = None

    with Camera(index) as cam:
        print("Running. Keys: q quit, c recalibrate, s snapshot.")
        while True:
            frame = cam.read()
            n_seen = calib.update(frame)
            warped = calib.warp(frame)

            display = frame.copy()
            draw_markers(display, calib.detections)
            status = f"markers {n_seen}/4"
            status += "  calibrated" if calib.is_calibrated else "  NOT calibrated"

            if warped is not None:
                stability.update(warped)
                stable = stability.is_stable()
                state = get_board_state(warped)
                if stable and state != last_printed:
                    print(f"\nBoard state:\n{format_state(state)}")
                    last_printed = state

                board_view = draw_debug(warped, state)
                label, color = ("STABLE", (0, 200, 0)) if stable else ("MOVING", (0, 0, 255))
                cv2.putText(board_view, label, (10, config.WARP_SIZE - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
                cv2.imshow("Board", board_view)

            cv2.putText(display, status, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imshow("Camera", cv2.resize(display, None, fx=0.75, fy=0.75))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                calib.reset()
                last_printed = None
                print("Calibration cleared; waiting for all 4 markers.")
            elif key == ord("s"):
                os.makedirs(SNAPSHOT_DIR, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(os.path.join(SNAPSHOT_DIR, f"{stamp}_raw.png"), frame)
                if warped is not None:
                    cv2.imwrite(os.path.join(SNAPSHOT_DIR, f"{stamp}_board.png"), warped)
                print(f"Saved snapshot {stamp} to {SNAPSHOT_DIR}/")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Vision-only demo: board finding and piece reading, no robot.

    python -m reacher.tictactoe.tools.vision_demo [camera_index]

Windows:
  "Camera": raw feed with the board outline (yellow = found, green = locked).
  "Board":  top-down board with the grid and detected pieces
            (blue = H human, pink = R robot).

The board state is printed whenever it changes while the scene is STABLE
(readings taken while a hand is moving over the board are unreliable).

Keys: q quit, c find the board again, b click the 4 corners yourself,
s save a snapshot to snapshots/.
"""

import os
import sys
import time

import cv2

from reacher.tictactoe import config
from reacher.tictactoe.calibration import BoardCalibrator
from reacher.tictactoe.camera import Camera
from reacher.tictactoe.play import Display
from reacher.tictactoe.vision import StabilityChecker, format_state, get_board_state

SNAPSHOT_DIR = "snapshots"


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else config.CAMERA_INDEX
    calib = BoardCalibrator()
    stability = StabilityChecker()
    last_printed = None

    with Camera(index) as cam:
        ui = Display(cam, calib)
        print("Running. Keys: q quit, c find board, b click corners, s snapshot.")
        while True:
            frame = ui.read()
            warped = state = None
            if not calib.locked:
                if ui.clicking is None:
                    calib.update(frame)
                status = "board found, hold still" if calib.candidate is not None else "looking for board"
            else:
                warped = calib.warp(frame)
                stability.update(warped)
                stable = stability.is_stable()
                state = get_board_state(warped)
                if stable and state != last_printed:
                    print(f"\nBoard state:\n{format_state(state)}")
                    last_printed = state
                status = "locked  " + ("STABLE" if stable else "MOVING")

            key = ui.show(status, warped, state)
            if key == ord("q"):
                break
            elif key == ord("c"):
                calib.reset()
                last_printed = None
            elif key == ord("b"):
                ui.start_clicking()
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

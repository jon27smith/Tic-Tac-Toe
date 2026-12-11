"""Teach the robot where the board's corners are (run once per board setup).

    python -m reacher.tictactoe.tools.teach_corners [--camera N] [--no_camera]

The leg goes limp. For each corner, guide the foot tip onto it by hand and
press SPACE in the camera window (or Enter with --no_camera). The joint
angles are read and forward kinematics gives the tip position. Last, move
the leg to a rest pose that does not block the camera's view of the board.

Corners are named as they appear in the camera window (TL = top-left on
screen); the window marks the corner to touch next.

Saves robot_calibration.json, then offers a test: the leg taps the 4
corners and the center using inverse kinematics.
"""

import argparse
import sys
import time

import cv2
import numpy as np

from reacher.tictactoe import config
from reacher.tictactoe.arm import Arm, BoardRegistration, IKError, RealLeg, foot_position
from reacher.tictactoe.calibration import find_board_corners
from reacher.tictactoe.camera import Camera

WINDOW = "Teach corners"


def read_steady(leg, n=10):
    """Average of n joint readings (less noise from a hand-held leg)."""
    qs = []
    for _ in range(n):
        qs.append(leg.read())
        time.sleep(0.02)
    return np.mean(qs, axis=0)


def wait_camera(cam, label, target_idx):
    """Show the camera with the next corner marked until SPACE (or q)."""
    while True:
        frame = cam.read()
        corners = find_board_corners(frame)
        if corners is not None:
            cv2.polylines(frame, [np.int32(corners)], True, (0, 255, 0), 2)
            if target_idx is not None:
                p = tuple(np.int32(corners[target_idx]))
                cv2.circle(frame, p, 25, (0, 0, 255), 4)
                cv2.putText(frame, config.CORNER_NAMES[target_idx], (p[0] + 30, p[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(frame, label + "  [SPACE ok, q quit]", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow(WINDOW, cv2.resize(frame, None, fx=config.DISPLAY_SCALE,
                                      fy=config.DISPLAY_SCALE))
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            return True
        if key == ord("q"):
            return False


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--no_camera", action="store_true",
                        help="prompt in the terminal instead of the camera window")
    args = parser.parse_args()

    leg = RealLeg()
    cam = None if args.no_camera else Camera(args.camera)

    def wait(label, target_idx=None):
        if cam is None:
            return input(f"{label}. Press Enter (q + Enter to quit/skip): ").strip() != "q"
        return wait_camera(cam, label, target_idx)

    corners, corner_q = {}, {}
    try:
        leg.go_limp()
        print("The leg is limp now. Hold it so it does not fall.")
        for i, name in enumerate(config.CORNER_NAMES):
            if not wait(f"Put the foot tip on corner {name}", i):
                sys.exit("Stopped; nothing saved.")
            q = read_steady(leg)
            corners[name], corner_q[name] = foot_position(q), q
            print(f"  {name}: tip at {np.round(corners[name] * 1000, 1)} mm, "
                  f"joints {np.round(q, 3)} rad")
        if not wait("Move the leg to a rest pose clear of the camera's view"):
            sys.exit("Stopped; nothing saved.")
        home_q = read_steady(leg)
        leg.hold()
        print("Holding the rest pose.")

        reg = BoardRegistration(corners, corner_q, home_q)
        sides, warp = reg.size_report()
        print("Board sides (mm): " + ", ".join(f"{k} {v:.0f}" for k, v in sides.items()))
        print(f"Corner BR is {warp:.1f} mm off the plane of the other three.")
        if max(sides.values()) - min(sides.values()) > 15 or warp > 10:
            print("WARNING: that is not a flat square. Check that each corner was "
                  "touched in the right order (see the camera window) and re-run.")
        reg.save()
        print(f"Saved {config.ROBOT_CALIB_FILE}.")

        arm = Arm(leg, reg)
        try:
            arm.check_reach()
        except IKError as e:
            sys.exit(f"Some of the board is out of reach: {e}")
        if wait("Saved. SPACE = test-tap the corners + center with IK"):
            if cam is not None:
                cv2.destroyAllWindows()
            arm.touch_corners()
            arm.tap_cell(1, 1)
            print("Done. If the taps landed on the corners, run:\n"
                  "    python -m reacher.tictactoe.play")
    finally:
        if cam is not None:
            cam.release()
        cv2.destroyAllWindows()
        leg.hold()  # never leave the leg limp
        leg.close()


if __name__ == "__main__":
    main()

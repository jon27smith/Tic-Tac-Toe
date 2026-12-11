"""Live webcam feed with resolution and FPS overlay.

    python -m reacher.tictactoe.tools.test_camera [camera_index]

Press q to quit.
"""

import sys
import time

import cv2

from reacher.tictactoe import config
from reacher.tictactoe.camera import Camera


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else config.CAMERA_INDEX
    with Camera(index) as cam:
        w, h = cam.resolution
        print(f"Camera {index} opened at {w}x{h} "
              f"(requested {config.FRAME_WIDTH}x{config.FRAME_HEIGHT})")
        fps, last = 0.0, time.time()
        while True:
            frame = cam.read()
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)  # smoothed
            last = now
            cv2.putText(frame, f"{frame.shape[1]}x{frame.shape[0]}  {fps:.1f} FPS",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow(f"Camera {index} (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

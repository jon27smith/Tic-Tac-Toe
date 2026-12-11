"""Save a printable sheet with the four board-corner ArUco markers.

    python -m reacher.tictactoe.tools.make_markers [output.png]

The sheet is laid out like the board (TL top-left, TR top-right, ...).
Cut the markers out, keeping the white border, and place one at each
board corner with its inner corner touching the corner of the grid.
"""

import sys

import cv2
import numpy as np

from reacher.tictactoe import config

MARKER_PX = 400  # marker size on the sheet
BORDER_PX = 60  # white quiet zone around each marker (needed for detection)
LABEL_PX = 60  # space under each marker for its label


def make_tile(dictionary, marker_id, label):
    """One marker with a white border and a 'label (ID n)' caption."""
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, MARKER_PX)
    tile = np.full((MARKER_PX + 2 * BORDER_PX + LABEL_PX,
                    MARKER_PX + 2 * BORDER_PX), 255, np.uint8)
    tile[BORDER_PX:BORDER_PX + MARKER_PX, BORDER_PX:BORDER_PX + MARKER_PX] = marker
    cv2.putText(tile, f"{label} (ID {marker_id})",
                (BORDER_PX, BORDER_PX + MARKER_PX + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    # Thin gray cut line around the tile.
    cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), 180, 1)
    return tile


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "aruco_markers.png"
    dictionary = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICT)
    tiles = {label: make_tile(dictionary, marker_id, label)
             for marker_id, label in config.MARKER_CORNERS.items()}
    sheet = np.vstack([np.hstack([tiles["TL"], tiles["TR"]]),
                       np.hstack([tiles["BL"], tiles["BR"]])])
    cv2.imwrite(out_path, sheet)
    print(f"Saved {out_path} ({sheet.shape[1]}x{sheet.shape[0]} px). "
          "Print at 100% scale; all four markers must be the same size.")


if __name__ == "__main__":
    main()

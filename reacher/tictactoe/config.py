"""Tunable settings for the tic-tac-toe vision pipeline."""

import cv2

# --- Camera ---
CAMERA_INDEX = 0  # 0 is usually the built-in laptop webcam
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# --- ArUco board markers ---
ARUCO_DICT = cv2.aruco.DICT_4X4_50
# Marker ID -> board corner it marks.
MARKER_CORNERS = {0: "TL", 1: "TR", 2: "BR", 3: "BL"}

# Side length (px) of the top-down board image.
WARP_SIZE = 600

# --- Piece colors (HSV, OpenCV scale: H 0-179, S 0-255, V 0-255) ---
# Placeholders: tune with `python -m reacher.tictactoe.tools.tune_hsv`.
# Each color is a list of (lower, upper) ranges. Red needs two ranges
# because its hue wraps around 0/179.
RED_HSV_RANGES = [
    ((0, 120, 70), (10, 255, 255)),
    ((170, 120, 70), (179, 255, 255)),
]
BLUE_HSV_RANGES = [
    ((100, 120, 50), (130, 255, 255)),
]

# --- Cell occupancy ---
CELL_INNER_FRACTION = 0.6  # only look at the central 60% of each cell
OCCUPIED_THRESHOLD = 0.15  # fraction of colored pixels to call a cell occupied

# --- Motion / stability ---
STABLE_FRAMES = 15  # consecutive still frames before the board is "stable"
STABLE_DIFF_THRESHOLD = 3.0  # mean abs grayscale diff (0-255) counted as still

"""Tunable settings for the tic-tac-toe robot."""

# --- Camera ---
CAMERA_INDEX = 0  # 0 is usually the built-in laptop webcam
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
DISPLAY_SCALE = 0.75  # size of the "Camera" window relative to the frame

# --- Board detection (plain black-and-white "#" grid, no markers) ---
# Corners are named as they appear in the camera window: TL is the corner
# that shows up top-left on screen. The robot taps them in this order.
CORNER_NAMES = ("TL", "TR", "BR", "BL")
# Side length (px) of the top-down board image.
WARP_SIZE = 600
# Adaptive threshold: a pixel is "line" if it is THRESH_C darker than the
# average of its neighbourhood (THRESH_BLOCK_FRAC of the frame height wide).
THRESH_BLOCK_FRAC = 1 / 12
THRESH_C = 12
# Size limits for the center cell, as a fraction of the frame area.
MIN_CELL_AREA_FRAC = 0.002
MAX_CELL_AREA_FRAC = 0.2
# Pixels more colorful than this are never grid lines (pieces are colorful).
LINE_MAX_SATURATION = 90
# The board must be found in the same place (within LOCK_TOLERANCE of the
# frame width) for BOARD_LOCK_SECONDS before it is locked in.
BOARD_LOCK_SECONDS = 1.0
LOCK_TOLERANCE = 0.015

# --- Piece colors (HSV, OpenCV scale: H 0-179, S 0-255, V 0-255) ---
# Starting values: tune with `python -m reacher.tictactoe.tools.tune_hsv`.
# Each color is a list of (lower, upper) ranges that are OR-ed together.
# Measured on the real pieces: blue ~(121, 108, 155), pink ~(167, 93, 255).
# The robot's orange/red body is strongly saturated (S 165-217, hue 176-3),
# so pink is capped at S 150 to never mistake the arm for a piece.
BLUE_HSV_RANGES = [  # human pieces
    ((105, 60, 60), (135, 255, 255)),
]
PINK_HSV_RANGES = [  # robot pieces (pale and bright)
    ((155, 45, 180), (178, 150, 255)),
]

# --- Cell occupancy ---
CELL_INNER_FRACTION = 0.6  # only look at the central 60% of each cell
OCCUPIED_THRESHOLD = 0.12  # fraction of colored pixels to call a cell occupied

# --- Motion / stability ---
STABLE_FRAMES = 15  # consecutive still frames before the board is "stable"
STABLE_DIFF_THRESHOLD = 3.0  # mean abs grayscale diff (0-255) counted as still
STATE_CONFIRM_SECONDS = 1.0  # a reading must hold this long to be trusted
CLEAR_SECONDS = 5.0  # empty board for this long -> start a new game

# --- Robot ---
# Written by tools/teach_corners.py: board corners in the robot base frame.
ROBOT_CALIB_FILE = "robot_calibration.json"
# The real leg's shoulder motor turns the opposite way to the FK model
# (same flip as reacher_manual_control.py).
REAL_JOINT_SIGNS = (1, -1, 1)
JOINT_LIMIT = 2.5  # rad; XL-320 range is +-150 deg (2.62 rad)
IK_MAX_ERROR = 0.002  # m; refuse a pose whose FK misses the target by more
IK_RESTARTS = 20  # extra Newton-Raphson runs if the first does not converge

HOVER_HEIGHT = 0.03  # m above the board between taps
TAP_PRESS_DEPTH = 0.003  # m past the taught surface, for a firm touch
TAP_DWELL = 0.3  # s held at the bottom of a tap
CART_SPEED = 0.08  # m/s for straight-line moves along the board
TAP_SPEED = 0.05  # m/s going down/up for a tap
JOINT_SPEED = 1.5  # rad/s, fastest joint, for moves to/from the rest pose
CONTROL_DT = 0.02  # s between commands when nothing else sets the pace
WAYPOINT_SPACING = 0.002  # m between IK solutions on a straight line

# Used by --sim when there is no robot_calibration.json: a 9 cm board
# lying flat in front of the simulated leg (robot base frame, metres).
SIM_BOARD_CORNERS = {
    "TL": (0.185, 0.045, -0.04),
    "TR": (0.185, -0.045, -0.04),
    "BR": (0.095, -0.045, -0.04),
    "BL": (0.095, 0.045, -0.04),
}
SIM_IK_SEED = (0.0, 1.0, 1.2)
SIM_HOME_Q = (0.0, 0.0, 0.0)

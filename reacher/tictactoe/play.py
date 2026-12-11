"""Play tic-tac-toe against the robot leg.

    python -m reacher.tictactoe.play              # real robot
    python -m reacher.tictactoe.play --sim        # PyBullet leg, real camera
    python -m reacher.tictactoe.play --camera 1 --mistake_rate 0.2

How a game goes:
  1. The camera finds the board (black "#" grid) and locks onto it.
  2. The robot taps the 4 corners (TL, TR, BR, BL) with IK. That means
     "your turn": the human (BLUE) always starts.
  3. The robot waits until the board has been still for a moment and shows
     exactly one new blue piece.
  4. The robot taps the cell it picks. The human puts a PINK piece there
     for it, then plays their next blue piece. Back to 3.
  5. At 3 in a row or a full board the game is over. Clear the board; once
     it has been empty for CLEAR_SECONDS the robot taps the corners again
     and a new game starts.

Keys (in the Camera or Board window):
  q quit   c find the board again   b click the 4 corners yourself
  n start a new game now
"""

import argparse
import sys
import time

import cv2
import numpy as np

from reacher.tictactoe import config, game
from reacher.tictactoe.arm import Arm, IKError, RealLeg, SimLeg, load_registration
from reacher.tictactoe.calibration import BoardCalibrator
from reacher.tictactoe.camera import Camera
from reacher.tictactoe.vision import (CELL_NAMES, HUMAN, ROBOT, StabilityChecker,
                                      draw_debug, format_state, get_board_state)

CAMERA_WIN = "Camera"
BOARD_WIN = "Board"

# Phases of the game loop.
FIND_BOARD = "find board"
TOUCH_CORNERS = "touch corners"
HUMAN_TURN = "human turn"
GAME_OVER = "game over"


class BoardWatcher:
    """Turns noisy per-frame readings into trusted board states.

    A reading is trusted once the scene has been still (no hand moving)
    and the reading has not changed for STATE_CONFIRM_SECONDS.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.stability = StabilityChecker()
        self.candidate = None
        self.since = time.time()

    def update(self, warped):
        """Returns (this frame's reading, stable?, trusted state or None)."""
        self.stability.update(warped)
        reading = get_board_state(warped)
        stable = self.stability.is_stable()
        now = time.time()
        if not stable or reading != self.candidate:
            self.candidate = reading if stable else None
            self.since = now
            return reading, stable, None
        if now - self.since >= config.STATE_CONFIRM_SECONDS:
            return reading, stable, reading
        return reading, stable, None


def check_human_move(state, robot_cells, human_cells):
    """Decide whether `state` shows the human's next move.

    robot_cells: cells the robot has tapped (should hold pink pieces).
    human_cells: blue pieces already accepted.
    Returns (new blue cell or None, message for the screen).
    """
    pinks = game.cells_of(state, ROBOT)
    blues = game.cells_of(state, HUMAN)
    missing = [c for c in robot_cells if c not in pinks]
    if missing:
        r, c = missing[-1]
        return None, f"Place a PINK piece on the {CELL_NAMES[r][c]} square for the robot"
    extra = pinks - set(robot_cells)
    if extra:
        r, c = sorted(extra)[0]
        return None, f"Pink piece on {CELL_NAMES[r][c]}: the robot did not pick it"
    if not human_cells <= blues:
        r, c = sorted(human_cells - blues)[0]
        return None, f"Blue piece missing from {CELL_NAMES[r][c]}: put it back"
    new = blues - human_cells
    if not new:
        return None, "Your turn: place a BLUE piece"
    if len(new) > 1:
        return None, "Only one blue piece per turn: remove the extra one"
    return new.pop(), ""


def announce(board):
    w = game.winner(board)
    print({HUMAN: "You win!", ROBOT: "Robot wins!", None: "Draw!"}[w]
          + f" Clear the board; a new game starts after {config.CLEAR_SECONDS:.0f} s empty.")


class Display:
    """Camera and Board windows, keys, and clicking corners by hand."""

    def __init__(self, cam, calib):
        self.cam = cam
        self.calib = calib
        self.frame = None
        self.clicking = None  # list of clicked corners while picking by hand
        self.frozen = None
        self.quit = False
        cv2.namedWindow(CAMERA_WIN)
        cv2.setMouseCallback(CAMERA_WIN, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and self.clicking is not None:
            s = config.DISPLAY_SCALE
            self.clicking.append((x / s, y / s))
            if len(self.clicking) == 4:
                self.calib.set_corners(self.clicking)
                self.clicking = self.frozen = None
                print("Board corners set by hand.")

    def start_clicking(self):
        self.calib.reset()
        self.frozen = self.frame.copy()
        self.clicking = []
        print("Click the board corners: top-left, top-right, bottom-right, bottom-left.")

    def read(self):
        self.frame = self.cam.read()
        return self.frame

    def show(self, status, warped=None, state=None, highlight=None, color=(0, 255, 255)):
        """Draw both windows and return the key pressed (or -1)."""
        if self.clicking is not None:
            view = self.frozen.copy()
            for i, (x, y) in enumerate(self.clicking):
                cv2.circle(view, (int(x), int(y)), 8, (0, 255, 0), -1)
                cv2.putText(view, config.CORNER_NAMES[i], (int(x) + 10, int(y) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            status = f"Click corner {config.CORNER_NAMES[len(self.clicking)]}"
        else:
            view = self.frame.copy()
            self.calib.draw(view)
        cv2.rectangle(view, (0, 0), (view.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(view, status, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.imshow(CAMERA_WIN, cv2.resize(view, None, fx=config.DISPLAY_SCALE,
                                          fy=config.DISPLAY_SCALE))
        if warped is not None and state is not None:
            cv2.imshow(BOARD_WIN, draw_debug(warped, state, highlight))
        return cv2.waitKey(1) & 0xFF

    def idle(self):
        """Keeps the camera window live while the robot moves."""
        self.read()
        if self.show("Robot moving...", color=(180, 60, 255)) == ord("q"):
            self.quit = True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true", help="use the PyBullet leg")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--mistake_rate", type=float, default=0.0,
                        help="chance (0-1) the robot plays a random move")
    args = parser.parse_args()

    try:
        reg = load_registration(args.sim)
    except FileNotFoundError as e:
        sys.exit(str(e))
    sides, warp = reg.size_report()
    print("Board registration (mm): " + ", ".join(f"{k} {v:.0f}" for k, v in sides.items()))

    leg = SimLeg(reg) if args.sim else RealLeg()
    calib = BoardCalibrator()
    watcher = BoardWatcher()

    with Camera(args.camera) as cam:
        ui = Display(cam, calib)
        arm = Arm(leg, reg, idle=ui.idle)
        try:
            arm.check_reach()
        except IKError as e:
            leg.close()
            sys.exit(f"The leg cannot reach the whole board ({e}).\n"
                     "Move the board closer or re-run tools/teach_corners.")
        ui.read()
        arm.go_home()

        phase = FIND_BOARD
        board = game.empty_board()
        robot_cells, human_cells = [], set()
        last_robot = None
        message, clear_since = "", None

        def new_game():
            nonlocal phase, board, robot_cells, human_cells, last_robot, clear_since
            board = game.empty_board()
            robot_cells, human_cells = [], set()
            last_robot = clear_since = None
            calib.reset()  # the board is empty: a good time to find it again
            phase = FIND_BOARD

        while not ui.quit:
            frame = ui.read()

            # 1. Board not locked (start, new game, or 'c'): look for it.
            if not calib.locked:
                if ui.clicking is None:
                    calib.update(frame)
                status = ("Board found, hold still..." if calib.candidate is not None
                          else "Looking for the board (press b to click its corners)")
                key = ui.show(status)
                if calib.locked:
                    print("Board locked.")
                    watcher.reset()
                    if phase == FIND_BOARD:
                        phase = TOUCH_CORNERS
            else:
                warped = calib.warp(frame)
                reading, stable, trusted = watcher.update(warped)

                # 2. Robot taps the corners: registration done, human's turn.
                if phase == TOUCH_CORNERS:
                    print("\n=== New game: touching the corners. You (BLUE) go first. ===")
                    ui.show("Touching the corners...", warped, reading)
                    arm.touch_corners()
                    watcher.reset()
                    phase = HUMAN_TURN
                    message = "Your turn: place a BLUE piece"
                    key = -1

                # 3./4. Wait for the human, then answer.
                elif phase == HUMAN_TURN:
                    if trusted is not None:
                        move, message = check_human_move(trusted, robot_cells, human_cells)
                        if move is not None:
                            human_cells.add(move)
                            board[move[0]][move[1]] = HUMAN
                            print(f"\nHuman played {CELL_NAMES[move[0]][move[1]]}:\n"
                                  f"{format_state(board)}")
                            if game.is_over(board):
                                phase = GAME_OVER
                                announce(board)
                            else:
                                r, c = game.best_move(board, args.mistake_rate)
                                print(f"Robot plays {CELL_NAMES[r][c]}")
                                ui.show(f"Robot plays {CELL_NAMES[r][c]}", warped, reading, (r, c))
                                arm.tap_cell(r, c)
                                watcher.reset()
                                robot_cells.append((r, c))
                                board[r][c] = ROBOT
                                last_robot = (r, c)
                                message = (f"Place a PINK piece on the {CELL_NAMES[r][c]} square, "
                                           "then your turn")
                                print(format_state(board))
                                if game.is_over(board):
                                    phase = GAME_OVER
                                    announce(board)
                    status = message if stable else "Waiting for the board to be still..."
                    key = ui.show(status, warped, reading, last_robot)

                # 5. Game over: wait for an empty board, then start again.
                elif phase == GAME_OVER:
                    w = game.winner(board)
                    result = {HUMAN: "You win!", ROBOT: "Robot wins!", None: "Draw!"}[w]
                    empty = stable and all(cell is None for row in reading for cell in row)
                    if not empty:
                        clear_since = None
                        status = f"{result} Clear the board to play again"
                    else:
                        clear_since = clear_since or time.time()
                        left = config.CLEAR_SECONDS - (time.time() - clear_since)
                        status = f"{result} New game in {max(left, 0):.0f} s"
                        if left <= 0:
                            new_game()
                    key = ui.show(status, warped, reading, last_robot)

            if key == ord("q"):
                break
            elif key == ord("c"):
                calib.reset()
                print("Looking for the board again.")
            elif key == ord("b"):
                ui.start_clicking()
            elif key == ord("n"):
                new_game()

        print("Quitting: moving to the rest pose.")
        arm.go_home()
    leg.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

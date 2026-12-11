"""Robot leg control for tic-tac-toe: board registration, IK and tapping.

Frames and conventions
  * All positions are in the robot base frame used by forward_kinematics
    (metres). Joint angles are in the FK model's convention; RealLeg flips
    the shoulder sign for the physical motors (config.REAL_JOINT_SIGNS).
  * The board is registered by its 4 corners (TL, TR, BR, BL, named as seen
    in the camera window). tools/teach_corners.py records them by guiding
    the limp leg onto each corner and running forward kinematics.
  * Every pose the leg is sent to on the board is solved with the course
    inverse kinematics (inverse_kinematics.calculate_inverse_kinematics).
"""

import json
import os
import time

import numpy as np

from reacher import forward_kinematics, inverse_kinematics
from reacher.tictactoe import config


class IKError(RuntimeError):
    """The leg cannot reach a requested point."""


def foot_position(q):
    """Foot tip xyz for joint angles q (FK)."""
    return forward_kinematics.fk_foot(np.asarray(q, float))[:3, 3]


def _newton(target, q):
    """Course IK from q, restarted until converged. Returns (q, FK error)."""
    for _ in range(1 + config.IK_RESTARTS):
        q = inverse_kinematics.calculate_inverse_kinematics(target, q)
        if np.linalg.norm(foot_position(q) - target) < config.IK_MAX_ERROR:
            break
    q = np.arctan2(np.sin(q), np.cos(q))
    return q, np.linalg.norm(foot_position(q) - target)


def solve_ik(target, seed, elbow_sign=0):
    """Joint angles that put the foot tip at target.

    Runs the Newton-Raphson IK (inverse_kinematics.calculate_inverse_kinematics)
    from seed, restarting from its own answer until the FK error is under
    IK_MAX_ERROR (its built-in stop rule can quit up to ~1 cm short).
    Angles are wrapped to [-pi, pi].

    elbow_sign (+1/-1) keeps the elbow bent one way: most points have two
    solutions, and flipping between them mid-move swings the whole leg.
    If the seed lands on the wrong bend or past JOINT_LIMIT, other seeds on
    the right bend are tried. Raises IKError if nothing valid is found.
    """
    target = np.asarray(target, float)
    seed = np.asarray(seed, float)
    seeds = [seed]
    if elbow_sign:
        seeds += [np.array([seed[0], seed[1] + d, elbow_sign * e])
                  for e in (0.3, 0.8, 1.5) for d in (0.0, -0.4, 0.4, -0.8, 0.8)]
    problem = None
    for s in seeds:
        q, err = _newton(target, s)
        if err > config.IK_MAX_ERROR:
            problem = problem or f"IK missed {np.round(target, 3)} by {err * 1000:.1f} mm (out of reach?)"
        elif elbow_sign and q[2] * elbow_sign < -0.05:
            problem = problem or f"IK for {np.round(target, 3)} only found the elbow bent the other way"
        elif np.any(np.abs(q) > config.JOINT_LIMIT):
            problem = (f"IK for {np.round(target, 3)} needs joint angles {np.round(q, 2)} "
                       f"past the +-{config.JOINT_LIMIT} rad limit")
        else:
            return q
    raise IKError(problem)


class BoardRegistration:
    """Where the board is relative to the robot.

    corners: {name: xyz} for TL, TR, BR, BL.
    corner_q: {name: joint angles} the leg had at each corner; used to seed
        IK so it stays in the same elbow configuration.
    home_q: rest pose, clear of the camera's view of the board.
    """

    def __init__(self, corners, corner_q, home_q):
        self.corners = {n: np.asarray(corners[n], float) for n in config.CORNER_NAMES}
        self.corner_q = {n: np.asarray(corner_q[n], float) for n in config.CORNER_NAMES}
        self.home_q = np.asarray(home_q, float)

        # Board normal, pointing to the side the leg approaches from: the
        # side the elbow was on while touching the corners.
        c = self.corners
        n = np.cross(c["BR"] - c["TL"], c["BL"] - c["TR"])
        n /= np.linalg.norm(n)
        elbow_side = np.mean([forward_kinematics.fk_elbow(self.corner_q[k])[:3, 3] - c[k]
                              for k in config.CORNER_NAMES], axis=0)
        self.normal = n if np.dot(n, elbow_side) > 0 else -n

        # Which way the elbow was mostly bent while touching the corners;
        # every IK solution keeps that bend.
        self.elbow_sign = 1 if sum(self.corner_q[k][2] for k in config.CORNER_NAMES) >= 0 else -1

    # --- board coordinates: u runs TL->TR (columns), v runs TL->BL (rows) ---
    def _bilinear(self, values, u, v):
        return ((1 - u) * (1 - v) * values["TL"] + u * (1 - v) * values["TR"]
                + u * v * values["BR"] + (1 - u) * v * values["BL"])

    def point(self, u, v):
        """xyz of board point (u, v); (0, 0) is TL, (1, 1) is BR."""
        return self._bilinear(self.corners, u, v)

    def seed(self, u, v):
        """IK starting guess for board point (u, v)."""
        return self._bilinear(self.corner_q, u, v)

    @staticmethod
    def cell_uv(row, col):
        return (col + 0.5) / 3, (row + 0.5) / 3

    @staticmethod
    def corner_uv(name):
        return {"TL": (0, 0), "TR": (1, 0), "BR": (1, 1), "BL": (0, 1)}[name]

    def size_report(self):
        """Side lengths (mm) and how far the 4th corner is off the plane."""
        c = self.corners
        sides = {f"{a}-{b}": 1000 * np.linalg.norm(c[a] - c[b])
                 for a, b in (("TL", "TR"), ("TR", "BR"), ("BR", "BL"), ("BL", "TL"))}
        n3 = np.cross(c["TR"] - c["TL"], c["BL"] - c["TL"])
        n3 /= np.linalg.norm(n3)
        warp = 1000 * abs(np.dot(c["BR"] - c["TL"], n3))
        return sides, warp

    # --- persistence ---
    def save(self, path=config.ROBOT_CALIB_FILE):
        data = {"corners": {k: v.tolist() for k, v in self.corners.items()},
                "corner_q": {k: v.tolist() for k, v in self.corner_q.items()},
                "home_q": self.home_q.tolist()}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path=config.ROBOT_CALIB_FILE):
        with open(path) as f:
            data = json.load(f)
        return cls(data["corners"], data["corner_q"], data["home_q"])

    @classmethod
    def sim_default(cls):
        """Registration for the simulator's made-up board (config.SIM_*)."""
        corner_q = {n: solve_ik(p, config.SIM_IK_SEED)
                    for n, p in config.SIM_BOARD_CORNERS.items()}
        return cls(config.SIM_BOARD_CORNERS, corner_q, config.SIM_HOME_Q)


# --- leg backends: read() / write(q) in FK-model joint angles -------------

class RealLeg:
    """The physical 3-motor leg (Dynamixel XL-320s)."""

    def __init__(self):
        from reacher.dynamixel_interface import Reacher
        self.robot = Reacher()
        if self.robot.num_motors != 3:
            raise RuntimeError(f"Expected 3 motors, found {self.robot.num_motors}: "
                               f"{self.robot.motor_IDs}. Is the motor power on? "
                               "(USB alone powers the U2D2, not the motors.)")
        self.signs = np.array(config.REAL_JOINT_SIGNS, float)

    def read(self):
        return self.robot.get_joint_positions() * self.signs

    def write(self, q):
        self.robot.set_joint_positions(np.asarray(q, float) * self.signs)

    def go_limp(self):
        """Torque off so the leg can be moved by hand."""
        self.robot.dxl_io.disable_torque(self.robot.motor_IDs)

    def hold(self):
        """Torque back on, holding the current pose (no jump)."""
        self.write(self.read())
        self.robot.dxl_io.enable_torque(self.robot.motor_IDs)

    def close(self):
        self.robot.dxl_io.close()


class SimLeg:
    """The PyBullet leg, for trying things out without hardware."""

    def __init__(self, registration=None):
        import pybullet as p
        from reacher import reacher_sim_utils
        self.p = p
        self.body = reacher_sim_utils.load_reacher()
        self.joint_ids = reacher_sim_utils.get_joint_ids(self.body)
        p.setRealTimeSimulation(1)
        if registration is not None:
            self.draw_board(registration)

    def draw_board(self, reg):
        """Board outline and cell centers as debug lines in the sim."""
        p = self.p
        names = config.CORNER_NAMES
        for a, b in zip(names, names[1:] + names[:1]):
            p.addUserDebugLine(reg.corners[a], reg.corners[b], [0, 0, 0], 3)
        for i in (1, 2):
            p.addUserDebugLine(reg.point(i / 3, 0), reg.point(i / 3, 1), [0, 0, 0], 2)
            p.addUserDebugLine(reg.point(0, i / 3), reg.point(1, i / 3), [0, 0, 0], 2)
        for n in names:
            p.addUserDebugText(n, reg.corners[n] + np.array([0, 0, 0.01]), [1, 0, 0], 1.2)

    def read(self):
        return np.array([self.p.getJointState(self.body, j)[0] for j in self.joint_ids[:3]])

    def write(self, q):
        for j, angle in zip(self.joint_ids, q):
            self.p.setJointMotorControl2(self.body, j, self.p.POSITION_CONTROL, angle, force=2.)

    def close(self):
        self.p.disconnect()


# --- motions ----------------------------------------------------------------

class Arm:
    """Moves the leg tip around the registered board.

    idle: called between commands during a move (e.g. to keep the camera
    window updating); if it takes longer than CONTROL_DT, that sets the
    command rate. Moves are timed, so the speed does not depend on it.
    """

    def __init__(self, leg, registration, idle=None):
        self.leg = leg
        self.reg = registration
        self.idle = idle or (lambda: time.sleep(config.CONTROL_DT))
        self.q = np.asarray(leg.read(), float)
        self.at_hover = None  # board (u, v) we are hovering over, if any

    # targets
    def hover_point(self, u, v):
        return self.reg.point(u, v) + config.HOVER_HEIGHT * self.reg.normal

    def press_point(self, u, v):
        return self.reg.point(u, v) - config.TAP_PRESS_DEPTH * self.reg.normal

    def check_reach(self):
        """Solve IK for every corner and cell (hover and press) up front.

        Raises IKError naming the first unreachable spot, so a bad
        registration fails before the leg moves.
        """
        spots = [(n, self.reg.corner_uv(n)) for n in config.CORNER_NAMES]
        spots += [(f"cell {r},{c}", self.reg.cell_uv(r, c)) for r in range(3) for c in range(3)]
        for name, (u, v) in spots:
            for target in (self.hover_point(u, v), self.press_point(u, v)):
                try:
                    solve_ik(target, self.reg.seed(u, v), self.reg.elbow_sign)
                except IKError as e:
                    raise IKError(f"{name}: {e}") from None

    # low-level moves
    def _play(self, path, duration):
        """Stream a joint path (N x 3, starting near self.q) over duration s."""
        t0 = time.time()
        while True:
            s = min(1.0, (time.time() - t0) / max(duration, 1e-6))
            x = s * (len(path) - 1)
            i = min(int(x), len(path) - 2) if len(path) > 1 else 0
            q = path[i] + (path[i + 1] - path[i]) * (x - i) if len(path) > 1 else path[0]
            self.leg.write(q)
            if s >= 1.0:
                break
            self.idle()
        self.q = np.asarray(path[-1], float)

    def move_joints(self, q_goal):
        """Joint-space move; the fastest joint goes at JOINT_SPEED."""
        q_goal = np.asarray(q_goal, float)
        duration = np.max(np.abs(q_goal - self.q)) / config.JOINT_SPEED
        self._play(np.array([self.q, q_goal]), duration)
        self.at_hover = None

    def move_line(self, p_goal, speed, seed=None):
        """Straight-line foot move, IK at every WAYPOINT_SPACING.

        All waypoints are solved before moving, so an IK failure leaves the
        leg where it is.
        """
        p0 = foot_position(self.q)
        p_goal = np.asarray(p_goal, float)
        dist = np.linalg.norm(p_goal - p0)
        n = max(1, int(np.ceil(dist / config.WAYPOINT_SPACING)))
        q = self.q if seed is None else np.asarray(seed, float)
        path = [self.q]
        for k in range(1, n + 1):
            q = solve_ik(p0 + (p_goal - p0) * k / n, q, self.reg.elbow_sign)
            path.append(q)
        self._play(np.array(path), dist / speed)

    # board moves
    def go_hover(self, u, v):
        """Move to HOVER_HEIGHT above board point (u, v)."""
        target = self.hover_point(u, v)
        if self.at_hover is not None:
            self.move_line(target, config.CART_SPEED)  # glide along the board
        else:
            self.move_joints(solve_ik(target, self.reg.seed(u, v), self.reg.elbow_sign))  # from rest
        self.at_hover = (u, v)

    def tap(self, u, v):
        """Hover over (u, v), touch it, and come back up."""
        self.go_hover(u, v)
        self.move_line(self.press_point(u, v), config.TAP_SPEED)
        t0 = time.time()
        while time.time() - t0 < config.TAP_DWELL:
            self.idle()
        self.move_line(self.hover_point(u, v), config.TAP_SPEED)
        self.at_hover = (u, v)

    def go_home(self):
        self.move_joints(self.reg.home_q)

    def touch_corners(self):
        """Tap TL, TR, BR, BL in turn, then return to rest."""
        for name in config.CORNER_NAMES:
            self.tap(*self.reg.corner_uv(name))
        self.go_home()

    def tap_cell(self, row, col):
        """Tap the center of a cell, then return to rest."""
        self.tap(*self.reg.cell_uv(row, col))
        self.go_home()


def load_registration(sim):
    """The taught registration, or the sim default when simulating."""
    if os.path.exists(config.ROBOT_CALIB_FILE):
        return BoardRegistration.load()
    if sim:
        return BoardRegistration.sim_default()
    raise FileNotFoundError(
        f"No {config.ROBOT_CALIB_FILE}. Teach the board corners first:\n"
        "    python -m reacher.tictactoe.tools.teach_corners")

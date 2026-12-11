"""Tic-tac-toe rules and the robot's move choice (minimax).

A board is a 3x3 list of HUMAN, ROBOT or None (see vision.py).
"""

import random
from functools import lru_cache

from reacher.tictactoe.vision import HUMAN, ROBOT

LINES = ([[(r, c) for c in range(3)] for r in range(3)]  # rows
         + [[(r, c) for r in range(3)] for c in range(3)]  # columns
         + [[(i, i) for i in range(3)], [(i, 2 - i) for i in range(3)]])  # diagonals


def empty_board():
    return [[None] * 3 for _ in range(3)]


def cells_of(board, player):
    """Set of (row, col) holding player's pieces."""
    return {(r, c) for r in range(3) for c in range(3) if board[r][c] == player}


def winner(board):
    """HUMAN or ROBOT if they have 3 in a row, else None."""
    for line in LINES:
        a, b, c = (board[r][col] for r, col in line)
        if a is not None and a == b == c:
            return a
    return None


def winning_line(board):
    """The 3 cells of the winning line, or None."""
    for line in LINES:
        a, b, c = (board[r][col] for r, col in line)
        if a is not None and a == b == c:
            return line
    return None


def is_full(board):
    return all(cell is not None for row in board for cell in row)


def is_over(board):
    return winner(board) is not None or is_full(board)


def _key(board):
    return tuple(cell for row in board for cell in row)


@lru_cache(maxsize=None)
def _score(key, to_move):
    """Minimax value for ROBOT: +10-depth win, 0 draw, -10+depth loss."""
    board = [list(key[i:i + 3]) for i in (0, 3, 6)]
    w = winner(board)
    empties = key.count(None)
    if w == ROBOT:
        return 10 + empties  # sooner wins score higher
    if w == HUMAN:
        return -10 - empties
    if empties == 0:
        return 0
    nxt = HUMAN if to_move == ROBOT else ROBOT
    scores = []
    for i, cell in enumerate(key):
        if cell is None:
            child = key[:i] + (to_move,) + key[i + 1:]
            scores.append(_score(child, nxt))
    return max(scores) if to_move == ROBOT else min(scores)


def best_move(board, mistake_rate=0.0):
    """(row, col) for the robot's next piece.

    Plays perfectly (never loses); ties between equally good moves are
    broken at random so games differ. With mistake_rate > 0 it sometimes
    plays a random empty cell instead, so the human can win.
    """
    key = _key(board)
    moves = [(i // 3, i % 3) for i, cell in enumerate(key) if cell is None]
    if not moves:
        raise ValueError("board is full")
    if random.random() < mistake_rate:
        return random.choice(moves)
    scored = []
    for r, c in moves:
        i = r * 3 + c
        child = key[:i] + (ROBOT,) + key[i + 1:]
        scored.append((_score(child, HUMAN), (r, c)))
    top = max(s for s, _ in scored)
    return random.choice([m for s, m in scored if s == top])

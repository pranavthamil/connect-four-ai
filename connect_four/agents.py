"""Players that can be entered into games and tournaments.

Every agent is called as agent(board, player) and returns a column.
"""

import random

from .game import valid_columns, winning_columns, opponent
from .heuristics import get_heuristic, make_heuristic, PRESETS
from .search import search, iterative_deepening


class RandomAgent:
    def __init__(self, seed=None, name="Random"):
        self.rng = random.Random(seed)
        self.name = name
        self.last = None

    def __call__(self, board, player):
        return self.rng.choice(valid_columns(board))


class GreedyAgent:
    """Wins if it can, blocks an immediate opponent win, otherwise plays randomly."""

    def __init__(self, seed=None, name="Greedy"):
        self.rng = random.Random(seed)
        self.name = name
        self.last = None

    def __call__(self, board, player):
        wins = winning_columns(board, player)
        if wins:
            return wins[0]
        blocks = winning_columns(board, opponent(player))
        if blocks:
            return blocks[0]
        return self.rng.choice(valid_columns(board))


class SearchAgent:
    """Minimax or alpha-beta agent with either a fixed depth or a time budget.

    After each move, `self.last` holds the SearchResult (nodes, time, depth).
    """

    def __init__(self, algorithm="alphabeta", depth=None, time_limit=None,
                 heuristic="enhanced", move_ordering=True, name=None):
        if (depth is None) == (time_limit is None):
            raise ValueError("Give exactly one of depth or time_limit")
        self.algorithm = algorithm
        self.depth = depth
        self.time_limit = time_limit
        if isinstance(heuristic, str):
            self.heuristic_name = heuristic
            self.heuristic = get_heuristic(heuristic)
        else:
            self.heuristic_name = "+".join(sorted(heuristic))
            self.heuristic = make_heuristic(heuristic)
        self.move_ordering = move_ordering
        self.name = name or self._default_name()
        self.last = None

    def _default_name(self):
        algo = "AB" if self.algorithm == "alphabeta" else "MM"
        if self.algorithm == "alphabeta" and not self.move_ordering:
            algo += "-noorder"
        budget = f"d{self.depth}" if self.depth else f"{int(self.time_limit * 1000)}ms"
        return f"{algo}-{self.heuristic_name}-{budget}"

    def __call__(self, board, player):
        if self.depth is not None:
            self.last = search(board, player, self.depth, self.algorithm,
                               self.heuristic, self.move_ordering)
        else:
            self.last = iterative_deepening(board, player, self.time_limit, self.algorithm,
                                            self.heuristic, self.move_ordering)
        return self.last.column

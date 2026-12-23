"""Minimax and alpha-beta search.

Scores are always from the AI player's point of view. A win is worth
WIN_SCORE plus the remaining search depth, so the AI prefers faster wins and,
when it is losing, prefers to lose as late as possible (which gives the
opponent more chances to make a mistake). The original project scored every
win the same, so the AI could pick a slower win over an immediate one.
"""

import time
from dataclasses import dataclass, field

from .game import (COLS, CENTER_COL, valid_columns, drop_piece, undo_piece,
                   is_winning_cell, is_full, opponent)
from .heuristics import get_heuristic

WIN_SCORE = 1_000_000

# Center columns first: they take part in the most winning lines, so they are
# usually the strongest moves. Searching strong moves first lets alpha-beta
# prune more of the tree.
CENTER_FIRST_ORDER = sorted(range(COLS), key=lambda c: abs(c - CENTER_COL))


class SearchTimeout(Exception):
    pass


@dataclass
class SearchStats:
    nodes: int = 0
    deadline: float | None = None

    def visit(self):
        self.nodes += 1
        # Checking the clock is relatively slow, so only do it every 1024 nodes
        if self.deadline is not None and self.nodes % 1024 == 0:
            if time.perf_counter() > self.deadline:
                raise SearchTimeout


@dataclass
class SearchResult:
    column: int
    score: float
    nodes: int
    time: float
    depth: int
    timed_out: bool = False
    depth_scores: dict = field(default_factory=dict)


def order_columns(columns, move_ordering, first=None):
    if move_ordering:
        columns = [c for c in CENTER_FIRST_ORDER if c in columns]
    if first is not None and first in columns:
        columns = [first] + [c for c in columns if c != first]
    return columns


def minimax(board, depth, maximizing, ai_player, heuristic, stats, move_ordering=False):
    """Plain minimax: searches every move to the given depth."""
    stats.visit()
    if depth == 0:
        return None, heuristic(board, ai_player)

    columns = order_columns(valid_columns(board), move_ordering)
    mover = ai_player if maximizing else opponent(ai_player)
    best_column = columns[0]
    best_score = float("-inf") if maximizing else float("inf")

    for col in columns:
        cell = drop_piece(board, col, mover)
        if is_winning_cell(board, cell, mover):
            score = WIN_SCORE + depth if maximizing else -WIN_SCORE - depth
        elif is_full(board):
            score = 0
        else:
            score = minimax(board, depth - 1, not maximizing, ai_player,
                            heuristic, stats, move_ordering)[1]
        undo_piece(board, cell)

        if (maximizing and score > best_score) or (not maximizing and score < best_score):
            best_score = score
            best_column = col

    return best_column, best_score


def alpha_beta(board, depth, alpha, beta, maximizing, ai_player, heuristic,
               stats, move_ordering=True, first=None):
    """Minimax with alpha-beta pruning.

    alpha: best score the AI is already guaranteed elsewhere in the tree.
    beta:  best score the opponent is already guaranteed elsewhere in the tree.
    Once alpha >= beta the rest of this branch cannot change the decision.
    Returns exactly the same score as minimax at the root.
    """
    stats.visit()
    if depth == 0:
        return None, heuristic(board, ai_player)

    columns = order_columns(valid_columns(board), move_ordering, first)
    mover = ai_player if maximizing else opponent(ai_player)
    best_column = columns[0]
    best_score = float("-inf") if maximizing else float("inf")

    for col in columns:
        cell = drop_piece(board, col, mover)
        if is_winning_cell(board, cell, mover):
            score = WIN_SCORE + depth if maximizing else -WIN_SCORE - depth
        elif is_full(board):
            score = 0
        else:
            score = alpha_beta(board, depth - 1, alpha, beta, not maximizing,
                               ai_player, heuristic, stats, move_ordering)[1]
        undo_piece(board, cell)

        if maximizing:
            if score > best_score:
                best_score, best_column = score, col
            alpha = max(alpha, best_score)
        else:
            if score < best_score:
                best_score, best_column = score, col
            beta = min(beta, best_score)
        if alpha >= beta:
            break

    return best_column, best_score


ALGORITHMS = ("minimax", "alphabeta")


def search(board, player, depth, algorithm="alphabeta", heuristic="enhanced",
           move_ordering=True):
    """Fixed-depth search from the root. Returns a SearchResult."""
    if isinstance(heuristic, str):
        heuristic = get_heuristic(heuristic)
    board = list(board)  # never modify the caller's board
    stats = SearchStats()
    start = time.perf_counter()
    if algorithm == "minimax":
        col, score = minimax(board, depth, True, player, heuristic, stats, move_ordering)
    elif algorithm == "alphabeta":
        col, score = alpha_beta(board, depth, float("-inf"), float("inf"), True,
                                player, heuristic, stats, move_ordering)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return SearchResult(col, score, stats.nodes, time.perf_counter() - start, depth)


def iterative_deepening(board, player, time_limit, algorithm="alphabeta",
                        heuristic="enhanced", move_ordering=True, max_depth=42):
    """Search depth 1, 2, 3, ... until the time limit runs out.

    The move from the deepest fully completed search is returned. With
    alpha-beta, the previous depth's best move is searched first, which
    improves pruning. This is how real game engines use a time budget, and it
    is the fairest way to compare algorithms: given the same time, how deep can
    each one search, and does that extra depth win more games?
    """
    if isinstance(heuristic, str):
        heuristic = get_heuristic(heuristic)
    board = list(board)
    start = time.perf_counter()
    stats = SearchStats(deadline=start + time_limit)
    columns = valid_columns(board)
    result = SearchResult(order_columns(columns, True)[0], 0, 0, 0, 0)
    remaining = sum(1 for v in board if v == 0)

    for depth in range(1, min(max_depth, remaining) + 1):
        try:
            if algorithm == "minimax":
                col, score = minimax(board, depth, True, player, heuristic, stats, move_ordering)
            else:
                col, score = alpha_beta(board, depth, float("-inf"), float("inf"), True,
                                        player, heuristic, stats, move_ordering,
                                        first=result.column if depth > 1 else None)
        except SearchTimeout:
            # The board may hold pieces from the interrupted search; it is a copy, so discard it
            result.timed_out = True
            break
        result.column, result.score, result.depth = col, score, depth
        result.depth_scores[depth] = score
        if abs(score) >= WIN_SCORE:  # forced win or loss found, deeper search won't change it
            break

    result.nodes = stats.nodes
    result.time = time.perf_counter() - start
    return result

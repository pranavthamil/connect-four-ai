import pytest

from connect_four.game import create_board, index, drop_piece
from connect_four.heuristics import get_heuristic
from connect_four.search import (minimax, alpha_beta, search, iterative_deepening,
                                 SearchStats, WIN_SCORE)
from connect_four.agents import SearchAgent, GreedyAgent, RandomAgent
from helpers import positions


@pytest.mark.parametrize("heuristic", ["original", "enhanced", "advanced"])
def test_alpha_beta_matches_minimax(heuristic):
    """Same order, same tie-breaking: alpha-beta must pick the same column and score."""
    h = get_heuristic(heuristic)
    for i, (board, player) in enumerate(positions(60, seed=10)):
        depth = 1 + i % 4
        mm = minimax(list(board), depth, True, player, h, SearchStats(), move_ordering=False)
        ab = alpha_beta(list(board), depth, float("-inf"), float("inf"), True, player, h,
                        SearchStats(), move_ordering=False)
        assert mm == ab


def test_move_ordering_keeps_the_same_score():
    """Ordering can break ties differently, but the root score must not change."""
    for i, (board, player) in enumerate(positions(60, seed=11)):
        depth = 1 + i % 4
        a = search(board, player, depth, "minimax", move_ordering=False)
        b = search(board, player, depth, "alphabeta", move_ordering=True)
        assert a.score == b.score


def test_alpha_beta_searches_fewer_nodes():
    board = create_board()
    mm = search(board, 1, 5, "minimax", move_ordering=False)
    ab = search(board, 1, 5, "alphabeta", move_ordering=False)
    ordered = search(board, 1, 5, "alphabeta", move_ordering=True)
    assert ordered.nodes < ab.nodes < mm.nodes


def test_search_does_not_modify_board():
    board, player = positions(1, seed=4)[0]
    before = list(board)
    search(board, player, 4)
    iterative_deepening(board, player, 0.05)
    assert board == before


def _board(cells_p1, cells_p2):
    board = create_board()
    for r, c in cells_p1:
        board[index(r, c)] = 1
    for r, c in cells_p2:
        board[index(r, c)] = 2
    return board


@pytest.mark.parametrize("algorithm", ["minimax", "alphabeta"])
def test_takes_immediate_win(algorithm):
    board = _board([(5, 0), (5, 1), (5, 2)], [(4, 0), (4, 1), (4, 2)])
    for depth in (1, 2, 3, 4):
        assert search(board, 1, depth, algorithm).column == 3


def test_blocks_immediate_loss():
    board = _board([(5, 6), (4, 6)], [(5, 0), (5, 1), (5, 2)])
    for depth in (2, 3, 4):
        assert search(board, 1, depth).column == 3


def test_prefers_faster_win():
    """Player 1 can win now in column 3; a deeper search must still take the immediate win."""
    board = _board([(5, 0), (5, 1), (5, 2), (4, 4), (5, 5)], [(4, 0), (4, 1), (5, 4), (4, 5), (3, 0)])
    result = search(board, 1, 5)
    assert result.column == 3
    assert result.score == WIN_SCORE + 5


def test_iterative_deepening_respects_time_and_reports_depth():
    board = create_board()
    result = iterative_deepening(board, 1, 0.2)
    assert result.depth >= 4
    assert result.time < 0.5
    assert result.column in range(7)


@pytest.mark.parametrize("agent", [RandomAgent(seed=0), GreedyAgent(seed=0),
                                   SearchAgent(depth=3), SearchAgent(time_limit=0.02)])
def test_agents_return_valid_columns(agent):
    for board, player in positions(20, seed=5):
        col = agent(board, player)
        assert board[col] == 0

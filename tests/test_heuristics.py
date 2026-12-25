import numpy as np
import pytest

from connect_four.game import to_grid
from connect_four.heuristics import evaluate, PRESETS, make_heuristic, ALL_FEATURES
from experiments import original_notebook as nb
from helpers import positions


@pytest.mark.parametrize("player", [1, 2])
def test_original_matches_notebook(player):
    for board, _ in positions(200, seed=1):
        grid = np.array(to_grid(board))
        assert evaluate(board, player, PRESETS["original"]) == nb.evaluate_board(grid, player)


@pytest.mark.parametrize("player", [1, 2])
def test_enhanced_matches_notebook(player):
    for board, _ in positions(200, seed=2):
        grid = np.array(to_grid(board))
        assert evaluate(board, player, PRESETS["enhanced"]) == nb.evaluate_board_enhanced(grid, player)


def test_every_feature_changes_some_score():
    """Each feature should have an effect on at least some positions (no dead features)."""
    boards = [b for b, _ in positions(300, seed=3, max_moves=30)]
    for feature in ALL_FEATURES:
        without = frozenset(ALL_FEATURES) - {feature}
        assert any(evaluate(b, 1, without) != evaluate(b, 1, ALL_FEATURES) for b in boards), feature


def test_unknown_feature_rejected():
    with pytest.raises(ValueError):
        make_heuristic({"windows", "nonsense"})


def _board(cells_p1, cells_p2):
    from connect_four.game import create_board, index
    board = create_board()
    for r, c in cells_p1:
        board[index(r, c)] = 1
    for r, c in cells_p2:
        board[index(r, c)] = 2
    return board


def test_tempo_uses_side_to_move():
    """Player 1 has a playable threat in column 3. It only counts as decisive if player 1 is to move."""
    tempo_only = {"tempo"}
    # 3 pieces each: player 1 to move, so player 1 wins next move
    p1_to_move = _board([(5, 0), (5, 1), (5, 2)], [(4, 0), (4, 1), (5, 6)])
    assert evaluate(p1_to_move, 1, tempo_only) > 0
    # One extra player 1 piece: player 2 to move and can block, so no bonus
    p2_to_move = _board([(5, 0), (5, 1), (5, 2), (3, 0)], [(4, 0), (4, 1), (5, 6)])
    assert evaluate(p2_to_move, 1, tempo_only) == 0


def test_tempo_detects_double_threat():
    """Player 2 to move, player 1 threatens to win in both columns 0 and 4: player 2 can't block both."""
    board = _board([(5, 1), (5, 2), (5, 3)], [(4, 1), (4, 2)])
    assert evaluate(board, 1, {"tempo"}) > 0
    assert evaluate(board, 2, {"tempo"}) < 0

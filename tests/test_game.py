from connect_four.game import (WINDOWS, create_board, drop_piece, check_win, is_winning_cell,
                               valid_columns, index, from_grid, to_grid, winning_columns,
                               player_to_move, is_full)


def test_window_count():
    assert len(WINDOWS) == 69
    assert len(set(WINDOWS)) == 69


def test_pieces_stack_from_bottom():
    board = create_board()
    assert drop_piece(board, 3, 1) == index(5, 3)
    assert drop_piece(board, 3, 2) == index(4, 3)


def test_full_column_not_valid():
    board = create_board()
    for i in range(6):
        drop_piece(board, 0, 1 + i % 2)
    assert 0 not in valid_columns(board)


def _place(cells, player=1):
    board = create_board()
    for r, c in cells:
        board[index(r, c)] = player
    return board


def test_horizontal_vertical_and_diagonal_wins():
    cases = [
        [(5, 0), (5, 1), (5, 2), (5, 3)],
        [(5, 6), (4, 6), (3, 6), (2, 6)],
        [(0, 0), (1, 1), (2, 2), (3, 3)],
        [(5, 0), (4, 1), (3, 2), (2, 3)],
        [(5, 3), (4, 4), (3, 5), (2, 6)],
    ]
    for cells in cases:
        board = _place(cells)
        assert check_win(board, 1)
        assert not check_win(board, 2)
        for r, c in cells:
            assert is_winning_cell(board, index(r, c), 1)


def test_three_is_not_a_win():
    assert not check_win(_place([(5, 0), (5, 1), (5, 2)]), 1)


def test_grid_round_trip():
    board = create_board()
    drop_piece(board, 2, 1)
    drop_piece(board, 4, 2)
    assert from_grid(to_grid(board)) == board


def test_winning_columns_does_not_change_board():
    board = _place([(5, 0), (5, 1), (5, 2)])
    before = list(board)
    assert winning_columns(board, 1) == [3]
    assert board == before


def test_player_to_move_and_full():
    board = create_board()
    assert player_to_move(board) == 1
    drop_piece(board, 0, 1)
    assert player_to_move(board) == 2
    assert not is_full(board)

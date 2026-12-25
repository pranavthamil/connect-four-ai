"""Core functions from the original class notebook, kept unchanged for reference.

Used by the tests (to check the refactored heuristics give identical scores)
and by the experiments (to measure how much faster the refactored engine is).
"""

import numpy as np


def create_empty_board():
    return np.zeros((6, 7), dtype=int)


def is_board_valid(board, chosen_col):
    return 0 <= chosen_col < 7 and board[0][chosen_col] == 0


def find_open_row(board, chosen_col):
    if is_board_valid(board, chosen_col):
        for i in range(5, -1, -1):
            if board[i][chosen_col] == 0:
                return i


def drop_piece(board, valid_row, chosen_col, player_num):
    if is_board_valid(board, chosen_col):
        board[valid_row][chosen_col] = player_num


def check_win(board, player):
    for row in range(6):
        for col in range(4):
            if all(board[row][col + i] == player for i in range(4)):
                return True
    for row in range(3):
        for col in range(7):
            if all(board[row + i][col] == player for i in range(4)):
                return True
    for row in range(3):
        for col in range(4):
            if all(board[row + i][col + i] == player for i in range(4)):
                return True
    for row in range(3, 6):
        for col in range(4):
            if all(board[row - i][col + i] == player for i in range(4)):
                return True
    return False


def get_valid_columns(board):
    return [c for c in range(7) if is_board_valid(board, c)]


def check_draw(board):
    return len(get_valid_columns(board)) == 0


def evaluate_window(window, player):
    score = 0
    opponent = 1 if player == 2 else 2
    if window.count(player) == 4:
        score += 100
    elif window.count(player) == 3 and window.count(0) == 1:
        score += 5
    elif window.count(player) == 2 and window.count(0) == 2:
        score += 2
    if window.count(opponent) == 3 and window.count(0) == 1:
        score -= 4
    return score


def evaluate_board(board, player):
    score = 0
    for r in range(6):
        for c in range(4):
            score += evaluate_window(list(board[r, c:c + 4]), player)
    for r in range(3):
        for c in range(7):
            score += evaluate_window(list(board[r:r + 4, c]), player)
    for r in range(3):
        for c in range(4):
            score += evaluate_window([board[r + i][c + i] for i in range(4)], player)
    for row in range(3, 6):
        for col in range(4):
            score += evaluate_window([board[row - i][col + i] for i in range(4)], player)
    return score


def evaluate_board_enhanced(board, player):
    valid_columns = get_valid_columns(board)
    score = evaluate_board(board, player)
    score += list(board[:, 3]).count(player) * 3
    opponent = 1 if player == 2 else 2
    for column in valid_columns:
        temp_board = board.copy()
        row = find_open_row(temp_board, column)
        drop_piece(temp_board, row, column, opponent)
        if check_win(temp_board, opponent):
            score -= 10
    return score


def is_terminal_node(board):
    return check_win(board, 1) or check_win(board, 2) or check_draw(board)


def minimax(board, depth, maximizing_player, ai_player, enhanced=False, counter=None):
    if counter is not None:
        counter[0] += 1
    valid_columns = get_valid_columns(board)
    opponent = 1 if ai_player == 2 else 2
    if is_terminal_node(board):
        if check_win(board, ai_player):
            return None, 1000000
        elif check_win(board, opponent):
            return None, -1000000
        return None, 0
    if depth == 0:
        if enhanced:
            return None, evaluate_board_enhanced(board, ai_player)
        return None, evaluate_board(board, ai_player)
    if maximizing_player:
        best_score, best_column = float("-inf"), valid_columns[0]
        for column in valid_columns:
            temp_board = board.copy()
            drop_piece(temp_board, find_open_row(temp_board, column), column, ai_player)
            score = minimax(temp_board, depth - 1, False, ai_player, enhanced, counter)[1]
            if score > best_score:
                best_score, best_column = score, column
        return best_column, best_score
    best_score, best_column = float("inf"), valid_columns[0]
    for column in valid_columns:
        temp_board = board.copy()
        drop_piece(temp_board, find_open_row(temp_board, column), column, opponent)
        score = minimax(temp_board, depth - 1, True, ai_player, enhanced, counter)[1]
        if score < best_score:
            best_score, best_column = score, column
    return best_column, best_score

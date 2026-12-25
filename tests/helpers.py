import random

from connect_four.game import create_board, valid_columns, drop_piece, is_winning_cell, is_full, opponent


def random_position(rng, max_moves=24):
    """A random position where the game is not over. Returns (board, player to move)."""
    while True:
        board, player = create_board(), 1
        over = False
        for _ in range(rng.randint(0, max_moves)):
            cell = drop_piece(board, rng.choice(valid_columns(board)), player)
            if is_winning_cell(board, cell, player) or is_full(board):
                over = True
                break
            player = opponent(player)
        if not over:
            return board, player


def positions(n, seed=0, max_moves=24):
    rng = random.Random(seed)
    return [random_position(rng, max_moves) for _ in range(n)]

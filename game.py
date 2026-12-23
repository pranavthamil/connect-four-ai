"""Connect Four rules.

The board is a flat list of 42 ints (0 = empty, 1 = player 1, 2 = player 2),
stored row by row with row 0 at the TOP, matching the original notebook's
6x7 numpy layout. A flat list is used instead of a numpy array because
reading single cells from a Python list is much faster, and the search reads
cells millions of times.
"""

ROWS = 6
COLS = 7
EMPTY = 0
CENTER_COL = 3


def index(row, col):
    return row * COLS + col


def _build_windows():
    """Every group of 4 cells that can form a win (69 in total)."""
    windows = []
    for r in range(ROWS):  # horizontal
        for c in range(COLS - 3):
            windows.append(tuple(index(r, c + i) for i in range(4)))
    for r in range(ROWS - 3):  # vertical
        for c in range(COLS):
            windows.append(tuple(index(r + i, c) for i in range(4)))
    for r in range(ROWS - 3):  # diagonal down-right
        for c in range(COLS - 3):
            windows.append(tuple(index(r + i, c + i) for i in range(4)))
    for r in range(3, ROWS):  # diagonal up-right
        for c in range(COLS - 3):
            windows.append(tuple(index(r - i, c + i) for i in range(4)))
    return windows


WINDOWS = _build_windows()

# For each cell, the windows that pass through it. Used to check whether the
# last move won without scanning the whole board.
CELL_WINDOWS = [[w for w in WINDOWS if cell in w] for cell in range(ROWS * COLS)]


def opponent(player):
    return 3 - player


def create_board():
    return [EMPTY] * (ROWS * COLS)


def from_grid(grid):
    """Convert a 6x7 nested list / numpy array (row 0 at top) to a flat board."""
    return [int(grid[r][c]) for r in range(ROWS) for c in range(COLS)]


def to_grid(board):
    return [board[r * COLS:(r + 1) * COLS] for r in range(ROWS)]


def is_valid_column(board, col):
    return 0 <= col < COLS and board[col] == EMPTY


def valid_columns(board):
    return [c for c in range(COLS) if board[c] == EMPTY]


def open_row(board, col):
    """Lowest empty row in a column, or None if the column is full."""
    for r in range(ROWS - 1, -1, -1):
        if board[index(r, col)] == EMPTY:
            return r
    return None


def drop_piece(board, col, player):
    """Place a piece in place and return the cell index it landed on."""
    cell = index(open_row(board, col), col)
    board[cell] = player
    return cell


def undo_piece(board, cell):
    board[cell] = EMPTY


def is_winning_cell(board, cell, player):
    """True if `player` has four in a row through `cell` (assumed to hold their piece)."""
    for a, b, c, d in CELL_WINDOWS[cell]:
        if board[a] == player and board[b] == player and board[c] == player and board[d] == player:
            return True
    return False


def check_win(board, player):
    for a, b, c, d in WINDOWS:
        if board[a] == player and board[b] == player and board[c] == player and board[d] == player:
            return True
    return False


def is_full(board):
    return all(board[c] != EMPTY for c in range(COLS))


def winning_columns(board, player):
    """Columns where `player` would win immediately by dropping a piece."""
    wins = []
    for col in valid_columns(board):
        cell = drop_piece(board, col, player)
        if is_winning_cell(board, cell, player):
            wins.append(col)
        undo_piece(board, cell)
    return wins


def player_to_move(board):
    """Player 1 always moves first, so equal piece counts means player 1 is to move."""
    ones = board.count(1)
    twos = board.count(2)
    return 1 if ones == twos else 2


def board_to_string(board):
    symbols = {0: ".", 1: "X", 2: "O"}
    rows = [" ".join(symbols[v] for v in row) for row in to_grid(board)]
    return "\n".join(rows + ["0 1 2 3 4 5 6"])

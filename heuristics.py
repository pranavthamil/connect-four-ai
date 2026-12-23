"""Board evaluation functions.

Every heuristic is built from the same set of features so each one can be
switched on or off independently. That makes ablation experiments possible:
measuring what each feature contributes on its own.

Features from the original project
----------------------------------
windows    Scores every group of 4 cells: +100 for four in a row, +5 for three
           of yours plus an empty cell, +2 for two of yours plus two empty
           cells, -4 for three of the opponent's plus an empty cell.
center     +3 for each of your pieces in the center column.
block      -10 for each column where the opponent could win on their next move.

Features added in this version
------------------------------
symmetric  Makes `windows` and `center` zero-sum: the opponent's groups of two
           and three and their center pieces count against you exactly as much
           as yours count for you. The original scoring rewarded your own
           shapes but mostly ignored the opponent's.
tempo      Uses whose turn it is. A leaf position is evaluated without knowing
           who moves next, but that changes everything: if the side to move
           has a winning move, they win; if the side to move has none and the
           other side has two different winning moves, the side to move can
           only block one. Such positions score +/-10,000 (still below a real
           win, so actual wins are always preferred). This also covers double
           threats.
parity     Late in the game, columns fill up and players are forced to play
           under threats. Player 1 tends to benefit from threats on odd rows
           counted from the bottom (1st, 3rd, 5th) and player 2 from even rows.
           +4 for each of your threats on a row that suits you, -4 for each of
           the opponent's threats on a row that suits them. Only threats that
           cannot be played yet are counted.
"""

from .game import ROWS, COLS, WINDOWS, CENTER_COL, EMPTY, index, opponent, player_to_move

ALL_FEATURES = ("windows", "center", "block", "symmetric", "tempo", "parity")

PRESETS = {
    "original": frozenset({"windows"}),
    "enhanced": frozenset({"windows", "center", "block"}),
    # `block` is left out because `tempo` handles immediate threats more precisely
    "advanced": frozenset({"windows", "center", "symmetric", "tempo", "parity"}),
}

FORCED_SCORE = 10_000
CENTER_CELLS = [index(r, CENTER_COL) for r in range(ROWS)]


def _playable_cells(board):
    """The cell where the next piece in each non-full column would land."""
    cells = set()
    for c in range(COLS):
        for r in range(ROWS - 1, -1, -1):
            cell = index(r, c)
            if board[cell] == EMPTY:
                cells.add(cell)
                break
    return cells


def good_parity(row, player):
    """Row counted from the bottom: player 1 wants odd rows, player 2 even rows."""
    row_from_bottom = ROWS - row
    return (row_from_bottom % 2 == 1) if player == 1 else (row_from_bottom % 2 == 0)


def evaluate(board, player, features=PRESETS["enhanced"]):
    """Score the board from `player`'s point of view (higher is better for `player`)."""
    opp = opponent(player)
    use_windows = "windows" in features
    symmetric = "symmetric" in features
    need_threats = "block" in features or "tempo" in features or "parity" in features
    score = 0
    my_threats = set()
    opp_threats = set()

    for window in WINDOWS:
        values = [board[i] for i in window]
        mine = values.count(player)
        theirs = values.count(opp)
        empty = 4 - mine - theirs

        if use_windows:
            if mine == 4:
                score += 100
            elif mine == 3 and empty == 1:
                score += 5
            elif mine == 2 and empty == 2:
                score += 2
            if theirs == 3 and empty == 1:
                score -= 5 if symmetric else 4
            elif symmetric and theirs == 2 and empty == 2:
                score -= 2

        if need_threats and empty == 1:
            if mine == 3:
                my_threats.add(window[values.index(EMPTY)])
            elif theirs == 3:
                opp_threats.add(window[values.index(EMPTY)])

    if "center" in features:
        score += 3 * sum(1 for cell in CENTER_CELLS if board[cell] == player)
        if symmetric:
            score -= 3 * sum(1 for cell in CENTER_CELLS if board[cell] == opp)

    if need_threats:
        playable = _playable_cells(board)
        my_now = my_threats & playable
        opp_now = opp_threats & playable

        if "block" in features:
            score -= 10 * len(opp_now)

        if "tempo" in features:
            if player_to_move(board) == player:
                if my_now:
                    score += FORCED_SCORE
                elif len(opp_now) >= 2:
                    score -= FORCED_SCORE
            else:
                if opp_now:
                    score -= FORCED_SCORE
                elif len(my_now) >= 2:
                    score += FORCED_SCORE

        if "parity" in features:
            for cell in my_threats - playable:
                if good_parity(cell // COLS, player):
                    score += 4
            for cell in opp_threats - playable:
                if good_parity(cell // COLS, opp):
                    score -= 4

    return score


def make_heuristic(features):
    features = frozenset(features)
    unknown = features - set(ALL_FEATURES)
    if unknown:
        raise ValueError(f"Unknown features: {sorted(unknown)}")

    def heuristic(board, player):
        return evaluate(board, player, features)

    heuristic.features = features
    return heuristic


def get_heuristic(name):
    """Look up a preset by name ('original', 'enhanced', 'advanced')."""
    return make_heuristic(PRESETS[name])

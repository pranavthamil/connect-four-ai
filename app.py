"""Play Connect Four against the AI.

Run locally with:
    streamlit run app.py
"""

import streamlit as st

from connect_four.game import (ROWS, COLS, WINDOWS, create_board, drop_piece, undo_piece,
                               is_valid_column, is_winning_cell, is_full, opponent)
from connect_four.heuristics import get_heuristic
from connect_four.search import search, iterative_deepening, WIN_SCORE
from connect_four.heuristics import FORCED_SCORE

st.set_page_config(page_title="Connect Four AI", page_icon="🔴", layout="wide")

HUMAN_COLOR = "#e63946"
AI_COLOR = "#f4c430"
HEURISTIC_HELP = {
    "advanced": "Symmetric scoring, side-to-move threat detection, threat parity and center control.",
    "enhanced": "Original scoring plus center control and a penalty for opponent threats.",
    "original": "Scores every group of four cells by how many pieces each side has in it.",
}


# ------------------------------------------------------------------ state
def new_game():
    st.session_state.board = create_board()
    st.session_state.moves = []
    st.session_state.winner = None      # None = in progress, 0 = draw, 1 or 2 = winner
    st.session_state.win_cells = []
    st.session_state.ai_log = []
    st.session_state.analysis = None


if "board" not in st.session_state:
    new_game()


# ------------------------------------------------------------------ sidebar settings
with st.sidebar:
    st.header("AI settings")
    algorithm_label = st.radio("Search algorithm", ["Alpha-beta pruning", "Minimax"],
                               help="Both choose the same moves at the same depth. "
                                    "Alpha-beta skips branches that can't change the result, so it's much faster.")
    algorithm = "alphabeta" if algorithm_label.startswith("Alpha") else "minimax"
    move_ordering = st.checkbox("Search center columns first", value=True,
                                help="Searching the strongest-looking moves first lets alpha-beta prune more.")
    budget = st.radio("Search limit", ["Fixed depth", "Time per move"], horizontal=True)
    if budget == "Fixed depth":
        max_depth = 6 if algorithm == "minimax" else 9
        depth = st.slider("Search depth (moves ahead)", 1, max_depth, min(5, max_depth))
        time_limit = None
    else:
        time_limit = st.select_slider("Time per move", [0.05, 0.1, 0.25, 0.5, 1.0, 2.0], value=0.5,
                                      format_func=lambda s: f"{s:g} s")
        depth = None
    heuristic = st.selectbox("Evaluation function", ["advanced", "enhanced", "original"])
    st.caption(HEURISTIC_HELP[heuristic])
    human_first = st.radio("Who moves first?", ["You", "AI"], horizontal=True) == "You"
    show_analysis = st.checkbox("Show the AI's evaluation of each column", value=False,
                                help="Runs one extra search per column after each AI move, so it's slower.")
    st.divider()
    if st.button("New game", width="stretch", type="primary"):
        new_game()
        st.rerun()

HUMAN = 1 if human_first else 2
AI = opponent(HUMAN)


# ------------------------------------------------------------------ game logic
def winning_cells(board, player):
    for window in WINDOWS:
        if all(board[i] == player for i in window):
            return list(window)
    return []


def play(col, player):
    board = st.session_state.board
    cell = drop_piece(board, col, player)
    st.session_state.moves.append(col)
    if is_winning_cell(board, cell, player):
        st.session_state.winner = player
        st.session_state.win_cells = winning_cells(board, player)
    elif is_full(board):
        st.session_state.winner = 0


def describe_score(score):
    if score >= WIN_SCORE:
        return "forced win found"
    if score <= -WIN_SCORE:
        return "expects to lose against perfect play"
    if score >= FORCED_SCORE / 2:
        return "winning threat"
    if score <= -FORCED_SCORE / 2:
        return "facing an unstoppable threat"
    return f"{score:+.0f}"


def column_analysis(board, player):
    """Score each column by searching the position after playing it."""
    h = get_heuristic(heuristic)
    search_depth = max(1, (depth or 5) - 1)
    rows = {}
    for col in range(COLS):
        if not is_valid_column(board, col):
            continue
        cell = drop_piece(board, col, player)
        if is_winning_cell(board, cell, player):
            rows[col] = "wins"
        elif is_full(board):
            rows[col] = "draw"
        else:
            r = search(board, opponent(player), search_depth, "alphabeta", h, True)
            rows[col] = describe_score(-r.score)
        undo_piece(board, cell)
    return rows


def ai_move():
    board = st.session_state.board
    if time_limit is not None:
        result = iterative_deepening(board, AI, time_limit, algorithm, heuristic, move_ordering)
    else:
        result = search(board, AI, depth, algorithm, heuristic, move_ordering)
    play(result.column, AI)
    st.session_state.ai_log.append({
        "move": len(st.session_state.moves),
        "column": result.column,
        "depth": result.depth,
        "positions searched": result.nodes,
        "time (ms)": round(result.time * 1000, 1),
        "evaluation": describe_score(result.score),
    })
    if show_analysis and st.session_state.winner is None:
        st.session_state.analysis = column_analysis(list(st.session_state.board), AI)
    else:
        st.session_state.analysis = None


def human_to_move():
    return len(st.session_state.moves) % 2 == (HUMAN - 1)


# If it's the AI's turn (AI moves first, or settings just changed), let it move.
if st.session_state.winner is None and not human_to_move():
    with st.spinner("AI is thinking..."):
        ai_move()


# ------------------------------------------------------------------ rendering
def markdown_table(headers, rows):
    """Build a table as Markdown. Streamlit's table widgets need the pyarrow
    library, which is broken in some Python setups (such as some Anaconda
    installs), so plain Markdown keeps the app working everywhere."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def board_svg(board, last_cell, win_cells):
    size, pad = 70, 8
    width, height = COLS * size + 2 * pad, ROWS * size + 2 * pad
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:560px">',
             f'<rect x="0" y="0" width="{width}" height="{height}" rx="16" fill="#1d4e89"/>']
    for r in range(ROWS):
        for c in range(COLS):
            cell = r * COLS + c
            cx, cy = pad + c * size + size / 2, pad + r * size + size / 2
            v = board[cell]
            fill = "#f1f1f1" if v == 0 else (HUMAN_COLOR if v == HUMAN else AI_COLOR)
            stroke = ' stroke="#ffffff" stroke-width="5"' if cell in win_cells else (
                ' stroke="#111111" stroke-width="3"' if cell == last_cell else "")
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{size * 0.4}" fill="{fill}"{stroke}/>')
    parts.append("</svg>")
    return "".join(parts)


st.title("Connect Four AI")
st.caption("Minimax with alpha-beta pruning and a hand-designed evaluation function. "
           "Change the settings on the left to make the AI stronger or weaker.")

left, right = st.columns([3, 2], gap="large")

with left:
    board = st.session_state.board
    winner = st.session_state.winner
    if winner is None:
        st.markdown(f"**Your move** — you are <span style='color:{HUMAN_COLOR}'>●</span> red",
                    unsafe_allow_html=True)
    elif winner == HUMAN:
        st.success("You win! 🎉")
    elif winner == AI:
        st.error("The AI wins.")
    else:
        st.info("It's a draw.")

    buttons = st.columns(COLS)
    for col in range(COLS):
        disabled = winner is not None or not is_valid_column(board, col)
        if buttons[col].button("⬇", key=f"drop{col}", disabled=disabled, width="stretch",
                               help=f"Drop in column {col}"):
            play(col, HUMAN)
            st.rerun()

    last_cell = None
    if st.session_state.moves:
        last_col = st.session_state.moves[-1]
        for r in range(ROWS):
            if board[r * COLS + last_col] != 0:
                last_cell = r * COLS + last_col
                break
    st.markdown(board_svg(board, last_cell, st.session_state.win_cells), unsafe_allow_html=True)

with right:
    st.subheader("What the AI did")
    log = st.session_state.ai_log
    if log:
        last = log[-1]
        a, b, c = st.columns(3)
        a.metric("Column", last["column"])
        b.metric("Depth searched", last["depth"])
        c.metric("Time", f"{last['time (ms)']:.0f} ms")
        st.metric("Positions searched", f"{last['positions searched']:,}")
        st.caption(f"Evaluation: {last['evaluation']}")
        if st.session_state.analysis:
            st.markdown("**Evaluation of each column after its move** (from the AI's side)")
            st.markdown(markdown_table(["Column", "Evaluation"],
                                       list(st.session_state.analysis.items())))
        with st.expander("All AI moves this game"):
            st.markdown(markdown_table(
                ["Move", "Column", "Depth", "Positions searched", "Time (ms)", "Evaluation"],
                [(m["move"], m["column"], m["depth"], f"{m['positions searched']:,}",
                  m["time (ms)"], m["evaluation"]) for m in log]))
    else:
        st.write("Make a move to see how the AI responds.")

    st.divider()
    st.markdown(
        "**How it works.** The AI looks ahead a number of moves, assumes you'll play your best reply, "
        "and scores the positions it reaches with an evaluation function. Alpha-beta pruning skips "
        "lines that can't change its decision, which lets it search several moves deeper in the same time."
    )

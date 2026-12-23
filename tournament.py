"""Game simulation, randomized openings and round-robin tournaments.

Search agents are deterministic: two of them playing from the empty board
would play the identical game every time. To get meaningful statistics, every
game starts from a short random opening, and each opening is played twice
with the colors swapped, so neither agent benefits from a lucky opening or
from moving first.
"""

import itertools
import random
import time

import pandas as pd

from .game import (create_board, valid_columns, drop_piece, is_winning_cell,
                   is_full, winning_columns, opponent, is_valid_column)


def random_openings(count, plies=4, seed=0):
    """Generate `count` distinct random openings of `plies` moves.

    Openings where someone already won, or where the side to move can win
    immediately, are skipped so no game is decided by the opening itself.
    """
    rng = random.Random(seed)
    openings, seen = [], set()
    attempts = 0
    while len(openings) < count:
        attempts += 1
        if attempts > count * 1000:
            raise RuntimeError("Could not generate enough distinct openings")
        board, player, moves, ok = create_board(), 1, [], True
        for _ in range(plies):
            col = rng.choice(valid_columns(board))
            cell = drop_piece(board, col, player)
            moves.append(col)
            if is_winning_cell(board, cell, player):
                ok = False
                break
            player = opponent(player)
        if not ok or winning_columns(board, player) or winning_columns(board, opponent(player)):
            continue
        key = tuple(moves)
        if key not in seen:
            seen.add(key)
            openings.append(moves)
    return openings


def play_game(agent1, agent2, opening=()):
    """Play one game. agent1 is player 1 (moves first). Returns a dict of results."""
    board = create_board()
    player = 1
    for col in opening:
        drop_piece(board, col, player)
        player = opponent(player)

    agents = {1: agent1, 2: agent2}
    times = {1: [], 2: []}
    nodes = {1: [], 2: []}
    depths = {1: [], 2: []}
    moves = list(opening)
    winner = 0

    while True:
        agent = agents[player]
        start = time.perf_counter()
        col = agent(list(board), player)
        elapsed = time.perf_counter() - start
        if col is None or not is_valid_column(board, col):
            raise ValueError(f"{getattr(agent, 'name', agent)} chose invalid column {col}")
        times[player].append(elapsed)
        last = getattr(agent, "last", None)
        if last is not None:
            nodes[player].append(last.nodes)
            depths[player].append(last.depth)

        cell = drop_piece(board, col, player)
        moves.append(col)
        if is_winning_cell(board, cell, player):
            winner = player
            break
        if is_full(board):
            break
        player = opponent(player)

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    return {
        "winner": winner,
        "num_moves": len(moves),
        "moves": "".join(map(str, moves)),
        "p1_avg_time": mean(times[1]), "p2_avg_time": mean(times[2]),
        "p1_avg_nodes": mean(nodes[1]), "p2_avg_nodes": mean(nodes[2]),
        "p1_avg_depth": mean(depths[1]), "p2_avg_depth": mean(depths[2]),
    }


def play_match(agent_a, agent_b, openings):
    """Play every opening twice with colors swapped. Returns one row per game."""
    rows = []
    for i, opening in enumerate(openings):
        for a_is_p1 in (True, False):
            p1, p2 = (agent_a, agent_b) if a_is_p1 else (agent_b, agent_a)
            g = play_game(p1, p2, opening)
            a, b = ("p1", "p2") if a_is_p1 else ("p2", "p1")
            a_num = 1 if a_is_p1 else 2
            if g["winner"] == 0:
                result = "draw"
            elif g["winner"] == a_num:
                result = "win"
            else:
                result = "loss"
            rows.append({
                "agent": agent_a.name, "opponent": agent_b.name,
                "opening": i, "agent_first": a_is_p1, "result": result,
                "num_moves": g["num_moves"], "moves": g["moves"],
                "agent_avg_time": g[f"{a}_avg_time"], "opponent_avg_time": g[f"{b}_avg_time"],
                "agent_avg_nodes": g[f"{a}_avg_nodes"], "opponent_avg_nodes": g[f"{b}_avg_nodes"],
                "agent_avg_depth": g[f"{a}_avg_depth"], "opponent_avg_depth": g[f"{b}_avg_depth"],
            })
    return pd.DataFrame(rows)


def round_robin(agents, openings, progress=True):
    """Every agent plays every other agent on every opening, both colors."""
    frames = []
    for a, b in itertools.combinations(agents, 2):
        if progress:
            print(f"  {a.name} vs {b.name}", flush=True)
        frames.append(play_match(a, b, openings))
    return pd.concat(frames, ignore_index=True)


def mirror(games):
    """Add each game from the opponent's point of view, so every agent has rows as 'agent'."""
    flipped = games.rename(columns={
        "agent": "opponent", "opponent": "agent",
        "agent_avg_time": "opponent_avg_time", "opponent_avg_time": "agent_avg_time",
        "agent_avg_nodes": "opponent_avg_nodes", "opponent_avg_nodes": "agent_avg_nodes",
        "agent_avg_depth": "opponent_avg_depth", "opponent_avg_depth": "agent_avg_depth",
    }).copy()
    flipped["result"] = flipped["result"].map({"win": "loss", "loss": "win", "draw": "draw"})
    flipped["agent_first"] = ~flipped["agent_first"]
    return pd.concat([games, flipped], ignore_index=True)


def summarize(games, by=("agent", "opponent")):
    """Win/loss/draw rates and a score (win = 1, draw = 0.5) per group."""
    g = games.groupby(list(by))
    out = pd.DataFrame({
        "games": g.size(),
        "wins": g["result"].apply(lambda r: (r == "win").sum()),
        "losses": g["result"].apply(lambda r: (r == "loss").sum()),
        "draws": g["result"].apply(lambda r: (r == "draw").sum()),
        "avg_time_ms": g["agent_avg_time"].mean() * 1000,
        "avg_nodes": g["agent_avg_nodes"].mean(),
        "avg_depth": g["agent_avg_depth"].mean(),
    })
    out["win_rate"] = out["wins"] / out["games"] * 100
    out["loss_rate"] = out["losses"] / out["games"] * 100
    out["draw_rate"] = out["draws"] / out["games"] * 100
    out["score"] = (out["wins"] + 0.5 * out["draws"]) / out["games"] * 100
    return out.reset_index()


def standings(games):
    """Overall table for a round robin: one row per agent, sorted by score."""
    table = summarize(mirror(games), by=("agent",))
    return table.sort_values("score", ascending=False).reset_index(drop=True)

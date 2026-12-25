"""Run all experiments and save raw results to results/raw/.

Usage:
    python -m experiments.run_experiments            # run everything
    python -m experiments.run_experiments --only e2  # run one experiment
    python -m experiments.run_experiments --quick    # small version for a smoke test

Every match is saved as soon as it finishes and skipped on the next run, so a
long run can be stopped and resumed. Delete results/raw/ to start fresh.

Experiments
-----------
e1  Search efficiency: positions searched and time per move for minimax,
    alpha-beta and alpha-beta with move ordering, on the same positions.
e2  Implementation speed: the original notebook engine vs. the refactored one.
e3  Heuristic ablation: each feature added or removed, against a fixed reference.
e4  Depth sweep: win rate against the Random and Greedy baselines by depth.
e5  Equal time budget: every algorithm gets the same time per move.
e6  Round-robin tournament between baselines and search configurations.
"""

import argparse
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from connect_four.agents import RandomAgent, GreedyAgent, SearchAgent  # noqa: E402
from connect_four.game import (create_board, valid_columns, drop_piece, is_winning_cell,  # noqa: E402
                               is_full, opponent, to_grid, winning_columns)
from connect_four.heuristics import PRESETS  # noqa: E402
from connect_four.search import search  # noqa: E402
from connect_four.tournament import random_openings, play_match  # noqa: E402
from experiments import original_notebook as nb  # noqa: E402

RAW = os.path.join(os.path.dirname(__file__), "..", "results", "raw")
SEED = 2026


def slug(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def cached_match(experiment, agent_a, agent_b, openings, extra=None):
    """Play a match unless its results are already saved."""
    folder = os.path.join(RAW, experiment)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, slug(f"{agent_a.name}__vs__{agent_b.name}") + ".csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    start = time.perf_counter()
    df = play_match(agent_a, agent_b, openings)
    for key, value in (extra or {}).items():
        df[key] = value
    df.to_csv(path, index=False)
    print(f"  {agent_a.name} vs {agent_b.name}: {len(df)} games, "
          f"{time.perf_counter() - start:.1f}s", flush=True)
    return df


def test_positions(count, seed, min_moves=4, max_moves=14):
    """Random mid-game positions with no immediate win for either side."""
    rng = random.Random(seed)
    result = []
    while len(result) < count:
        board, player, over = create_board(), 1, False
        for _ in range(rng.randint(min_moves, max_moves)):
            cell = drop_piece(board, rng.choice(valid_columns(board)), player)
            if is_winning_cell(board, cell, player) or is_full(board):
                over = True
                break
            player = opponent(player)
        if not over and not winning_columns(board, player) and not winning_columns(board, opponent(player)):
            result.append((board, player))
    return result


# ---------------------------------------------------------------- e1
def e1_search_efficiency(quick):
    out = os.path.join(RAW, "e1_search_efficiency.csv")
    if os.path.exists(out):
        print("e1: already done")
        return
    positions = test_positions(8 if quick else 30, SEED)
    methods = [
        ("Minimax", "minimax", False, 3 if quick else 6),
        ("Alpha-beta", "alphabeta", False, 4 if quick else 7),
        ("Alpha-beta + ordering", "alphabeta", True, 5 if quick else 8),
    ]
    rows = []
    for name, algorithm, ordering, max_depth in methods:
        for depth in range(1, max_depth + 1):
            for i, (board, player) in enumerate(positions):
                r = search(board, player, depth, algorithm, "enhanced", ordering)
                rows.append({"method": name, "depth": depth, "position": i, "nodes": r.nodes,
                             "time_ms": r.time * 1000, "score": r.score, "column": r.column})
            print(f"  e1 {name} depth {depth} done", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


# ---------------------------------------------------------------- e2
def e2_implementation_speed(quick):
    out = os.path.join(RAW, "e2_implementation_speed.csv")
    if os.path.exists(out):
        print("e2: already done")
        return
    positions = test_positions(3 if quick else 10, SEED + 1)
    rows = []
    for depth in (1, 2, 3) if quick else (1, 2, 3, 4):
        for i, (board, player) in enumerate(positions):
            grid = np.array(to_grid(board))
            counter = [0]
            start = time.perf_counter()
            nb.minimax(grid, depth, True, player, True, counter)
            old_time = time.perf_counter() - start
            new = search(board, player, depth, "minimax", "enhanced", move_ordering=False)
            rows.append({"depth": depth, "position": i,
                         "notebook_time_ms": old_time * 1000, "notebook_nodes": counter[0],
                         "refactored_time_ms": new.time * 1000, "refactored_nodes": new.nodes})
        print(f"  e2 depth {depth} done", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


# ---------------------------------------------------------------- e3
ADV = PRESETS["advanced"]
ABLATION_VARIANTS = {
    # Adding features one at a time to the original
    "windows + center": {"windows", "center"},
    "windows + block": {"windows", "block"},
    "enhanced (windows + center + block)": PRESETS["enhanced"],
    "windows + symmetric": {"windows", "symmetric"},
    "windows + tempo": {"windows", "tempo"},
    "windows + parity": {"windows", "parity"},
    "advanced (all new features)": ADV,
    # Removing one feature at a time from advanced
    "advanced - center": ADV - {"center"},
    "advanced - symmetric": ADV - {"symmetric"},
    "advanced - tempo": ADV - {"tempo"},
    "advanced - parity": ADV - {"parity"},
}


def e3_heuristic_ablation(quick):
    openings = random_openings(6 if quick else 75, plies=4, seed=SEED + 3)
    depths = (2,) if quick else (2, 4)
    for depth in depths:
        reference = SearchAgent(depth=depth, heuristic="original", name=f"REF-original-d{depth}")
        for label, features in ABLATION_VARIANTS.items():
            agent = SearchAgent(depth=depth, heuristic=features, name=f"{label} d{depth}")
            cached_match("e3", agent, reference, openings,
                         {"variant": label, "depth": depth, "reference": "original"})


# ---------------------------------------------------------------- e4
def e4_depth_sweep(quick):
    openings = random_openings(5 if quick else 50, plies=3, seed=SEED + 4)
    depths = range(1, 4) if quick else range(1, 7)
    for heuristic in ("original", "advanced"):
        for depth in depths:
            agent = SearchAgent(depth=depth, heuristic=heuristic)
            for baseline in (RandomAgent(seed=SEED), GreedyAgent(seed=SEED)):
                cached_match("e4", agent, baseline, openings,
                             {"heuristic": heuristic, "depth": depth, "baseline": baseline.name})


# ---------------------------------------------------------------- e5
def e5_equal_time(quick):
    openings = random_openings(4 if quick else 40, plies=4, seed=SEED + 5)
    budget = 0.02 if quick else 0.05
    agents = [
        SearchAgent(algorithm="minimax", time_limit=budget, move_ordering=False),
        SearchAgent(algorithm="alphabeta", time_limit=budget, move_ordering=False),
        SearchAgent(algorithm="alphabeta", time_limit=budget, move_ordering=True),
    ]
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            cached_match("e5", agents[j], agents[i], openings, {"budget_ms": budget * 1000})


# ---------------------------------------------------------------- e6
def e6_tournament(quick):
    openings = random_openings(4 if quick else 25, plies=4, seed=SEED + 6)
    if quick:
        agents = [RandomAgent(seed=SEED), GreedyAgent(seed=SEED), SearchAgent(depth=2),
                  SearchAgent(depth=3, heuristic="advanced")]
    else:
        agents = [RandomAgent(seed=SEED), GreedyAgent(seed=SEED)]
        for depth in (2, 4):
            for heuristic in ("original", "enhanced", "advanced"):
                agents.append(SearchAgent(depth=depth, heuristic=heuristic))
        agents.append(SearchAgent(depth=6, heuristic="advanced"))
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            cached_match("e6", agents[i], agents[j], openings)


EXPERIMENTS = {
    "e1": e1_search_efficiency,
    "e2": e2_implementation_speed,
    "e3": e3_heuristic_ablation,
    "e4": e4_depth_sweep,
    "e5": e5_equal_time,
    "e6": e6_tournament,
}


def main():
    global RAW
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=EXPERIMENTS, help="experiments to run")
    parser.add_argument("--quick", action="store_true", help="small run for a smoke test")
    args = parser.parse_args()
    if args.quick:
        RAW = os.path.join(RAW, "..", "raw_quick")
    os.makedirs(RAW, exist_ok=True)
    for name in args.only or EXPERIMENTS:
        print(f"Running {name}: {EXPERIMENTS[name].__name__}", flush=True)
        EXPERIMENTS[name](args.quick)


if __name__ == "__main__":
    main()

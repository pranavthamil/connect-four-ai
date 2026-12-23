"""Turn the raw experiment data in results/raw/ into summary tables and figures.

Usage:
    python -m experiments.make_figures
"""

import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from connect_four.tournament import summarize, standings, mirror  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "results", "raw")
TABLES = os.path.join(ROOT, "results", "tables")
FIGURES = os.path.join(ROOT, "results", "figures")

METHOD_ORDER = ["Minimax", "Alpha-beta", "Alpha-beta + ordering"]
PALETTE = {"Minimax": "#d1495b", "Alpha-beta": "#edae49", "Alpha-beta + ordering": "#00798c"}

sns.set_theme(style="whitegrid", context="notebook")


def load(folder):
    files = sorted(glob.glob(os.path.join(RAW, folder, "*.csv")))
    if not files:
        return None
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def save(fig, name):
    path = os.path.join(FIGURES, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  wrote", os.path.relpath(path, ROOT))


def ci95(score_pct, games):
    """Approximate 95% confidence interval half-width for a score percentage."""
    p = score_pct / 100
    return 1.96 * np.sqrt(p * (1 - p) / games) * 100


def search_efficiency():
    df = pd.read_csv(os.path.join(RAW, "e1_search_efficiency.csv"))
    table = df.groupby(["method", "depth"])[["nodes", "time_ms"]].mean().reset_index()
    table.to_csv(os.path.join(TABLES, "search_efficiency.csv"), index=False)

    # Check that every method found the same score on every position
    scores = df.pivot_table(index=["depth", "position"], columns="method", values="score")
    mismatches = int((scores.nunique(axis=1) > 1).sum())
    print(f"  search score mismatches between methods: {mismatches}")

    for column, label, name in [("nodes", "Positions searched per move", "search_nodes.png"),
                                ("time_ms", "Time per move (ms)", "search_time.png")]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.lineplot(data=table, x="depth", y=column, hue="method", hue_order=METHOD_ORDER,
                     palette=PALETTE, marker="o", ax=ax)
        ax.set_yscale("log")
        ax.set_xlabel("Search depth")
        ax.set_ylabel(label + " (log scale)")
        ax.set_title(f"{label.split(' per')[0]} vs. search depth (30 mid-game positions)")
        ax.legend(title=None)
        save(fig, name)

    wide = table.pivot(index="depth", columns="method", values="nodes")
    wide["reduction (minimax / AB+ordering)"] = wide["Minimax"] / wide["Alpha-beta + ordering"]
    return table, wide, mismatches


def implementation_speed():
    df = pd.read_csv(os.path.join(RAW, "e2_implementation_speed.csv"))
    table = df.groupby("depth")[["notebook_time_ms", "refactored_time_ms",
                                 "notebook_nodes", "refactored_nodes"]].mean()
    table["speedup"] = table["notebook_time_ms"] / table["refactored_time_ms"]
    table["notebook_us_per_node"] = table["notebook_time_ms"] * 1000 / table["notebook_nodes"]
    table["refactored_us_per_node"] = table["refactored_time_ms"] * 1000 / table["refactored_nodes"]
    table.reset_index().to_csv(os.path.join(TABLES, "implementation_speed.csv"), index=False)

    long = table.reset_index().melt(id_vars="depth", value_vars=["notebook_time_ms", "refactored_time_ms"],
                                    var_name="version", value_name="ms")
    long["version"] = long["version"].map({"notebook_time_ms": "Original notebook",
                                           "refactored_time_ms": "Refactored engine"})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=long, x="depth", y="ms", hue="version", palette=["#999999", "#00798c"], ax=ax)
    ax.set_yscale("log")
    ax.set_xlabel("Minimax search depth")
    ax.set_ylabel("Time per move (ms, log scale)")
    ax.set_title("Same algorithm, faster engine (plain minimax, enhanced heuristic)")
    ax.legend(title=None)
    save(fig, "implementation_speed.png")
    return table


def heuristic_ablation():
    df = load("e3")
    table = summarize(df, by=("depth", "variant"))
    table["ci95"] = ci95(table["score"], table["games"])
    table.to_csv(os.path.join(TABLES, "heuristic_ablation.csv"), index=False)

    order = ["windows + center", "windows + block", "enhanced (windows + center + block)",
             "windows + symmetric", "windows + tempo", "windows + parity",
             "advanced (all new features)", "advanced - center", "advanced - symmetric",
             "advanced - tempo", "advanced - parity"]
    depths = sorted(table["depth"].unique())
    fig, axes = plt.subplots(1, len(depths), figsize=(6.5 * len(depths), 6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, depth in zip(axes, depths):
        sub = table[table["depth"] == depth].set_index("variant").loc[order].reset_index()
        colors = ["#00798c" if v.startswith("advanced (") else
                  "#999999" if v.startswith("enhanced") else "#7fb7be" for v in sub["variant"]]
        ax.barh(sub["variant"], sub["score"], xerr=sub["ci95"], color=colors,
                error_kw={"ecolor": "#333333", "capsize": 3})
        ax.axvline(50, color="#d1495b", linestyle="--", linewidth=1)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Score vs. original heuristic (%)\nwin = 1, draw = 0.5; dashed line = even")
        ax.set_title(f"Depth {depth} ({int(sub['games'].iloc[0])} games each)")
    axes[0].invert_yaxis()  # axes share y, so invert once
    fig.suptitle("Heuristic ablation: each variant against the original heuristic at the same depth")
    save(fig, "heuristic_ablation.png")
    return table


def depth_sweep():
    df = load("e4")
    table = summarize(df, by=("heuristic", "depth", "baseline"))
    table.to_csv(os.path.join(TABLES, "depth_sweep.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, baseline in zip(axes, ["Random", "Greedy"]):
        sub = table[table["baseline"] == baseline]
        sns.lineplot(data=sub, x="depth", y="win_rate", hue="heuristic", marker="o",
                     palette={"original": "#999999", "advanced": "#00798c"}, ax=ax)
        ax.set_ylim(40, 102)
        ax.set_xlabel("Search depth")
        ax.set_ylabel("Win rate (%)")
        ax.set_title(f"Against {baseline} ({int(sub['games'].iloc[0])} games per point)")
        ax.legend(title="Heuristic")
    save(fig, "depth_sweep.png")
    return table


def equal_time():
    df = load("e5")
    budget = df["budget_ms"].iloc[0]
    pairs = summarize(df)
    pairs.to_csv(os.path.join(TABLES, "equal_time_pairs.csv"), index=False)
    per_agent = summarize(mirror(df), by=("agent",))
    names = {"MM-enhanced-50ms": "Minimax", "AB-noorder-enhanced-50ms": "Alpha-beta",
             "AB-enhanced-50ms": "Alpha-beta + ordering"}
    per_agent["method"] = per_agent["agent"].map(names)
    per_agent.to_csv(os.path.join(TABLES, "equal_time_agents.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sub = per_agent.set_index("method").loc[METHOD_ORDER].reset_index()
    axes[0].bar(sub["method"], sub["avg_depth"], color=[PALETTE[m] for m in sub["method"]])
    axes[0].set_ylabel("Average depth reached")
    axes[0].set_title(f"Depth reached with {int(budget)} ms per move")
    for i, v in enumerate(sub["avg_depth"]):
        axes[0].text(i, v + 0.05, f"{v:.1f}", ha="center")

    pairs["label"] = pairs["agent"].map(names) + "\nvs. " + pairs["opponent"].map(names)
    pairs["ci95"] = ci95(pairs["score"], pairs["games"])
    axes[1].bar(pairs["label"], pairs["score"], yerr=pairs["ci95"], capsize=4,
                color=[PALETTE[names[a]] for a in pairs["agent"]])
    axes[1].axhline(50, color="#333333", linestyle="--", linewidth=1)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Score of first-named method (%)")
    axes[1].set_title(f"Head-to-head with equal time ({int(pairs['games'].iloc[0])} games each)")
    axes[1].tick_params(axis="x", labelsize=9)
    save(fig, "equal_time.png")
    return per_agent, pairs


def tournament():
    df = load("e6")
    table = standings(df)
    table.to_csv(os.path.join(TABLES, "tournament_standings.csv"), index=False)

    order = list(table["agent"])
    matrix = summarize(mirror(df)).pivot(index="agent", columns="opponent", values="score")
    matrix = matrix.loc[order, order]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(matrix, annot=True, fmt=".0f", cmap="RdYlGn", vmin=0, vmax=100, center=50,
                cbar_kws={"label": "Score of row agent (%)"}, ax=ax, linewidths=0.5)
    ax.set_xlabel("Opponent")
    ax.set_ylabel("Agent")
    ax.set_title(f"Round-robin tournament ({int(len(df) / (len(order) * (len(order) - 1) / 2))} games per pairing)")
    save(fig, "tournament_heatmap.png")

    search_only = table[table["agent"].str.startswith("AB")].copy()
    search_only["heuristic"] = search_only["agent"].str.split("-").str[1]
    search_only["depth"] = search_only["agent"].str.extract(r"d(\d+)$")[0].astype(int)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    colors = {"original": "#999999", "enhanced": "#edae49", "advanced": "#00798c"}
    for _, row in search_only.iterrows():
        ax.scatter(row["avg_time_ms"], row["score"], s=80, color=colors[row["heuristic"]])
        ax.annotate(f"d{row['depth']}", (row["avg_time_ms"], row["score"]),
                    textcoords="offset points", xytext=(7, -4), fontsize=9)
    for name, color in colors.items():
        ax.scatter([], [], color=color, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("Average time per move (ms, log scale)")
    ax.set_ylabel("Tournament score (%)")
    ax.set_title("Playing strength vs. computational cost")
    ax.legend(title="Heuristic")
    save(fig, "strength_vs_cost.png")
    return table


def main():
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    print("Search efficiency")
    _, wide, _ = search_efficiency()
    print(wide.round(1).to_string())
    print("Implementation speed")
    print(implementation_speed().round(2).to_string())
    print("Heuristic ablation")
    print(heuristic_ablation()[["depth", "variant", "games", "score", "ci95"]].round(1).to_string())
    print("Depth sweep")
    print(depth_sweep()[["heuristic", "depth", "baseline", "win_rate"]].to_string())
    print("Equal time budget")
    per_agent, pairs = equal_time()
    print(per_agent[["method", "score", "avg_depth"]].round(2).to_string())
    print(pairs[["agent", "opponent", "score"]].round(1).to_string())
    print("Tournament")
    print(tournament()[["agent", "score", "avg_time_ms"]].round(2).to_string())


if __name__ == "__main__":
    main()

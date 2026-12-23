# Connect Four AI: Search Optimization, Heuristic Design and Benchmarking

A Connect Four AI built with minimax search, extended with alpha-beta pruning, move ordering, iterative deepening and a redesigned evaluation function, then measured across about 7,700 benchmark games.

**[▶ Play against the AI](#)** · **[Results notebook](notebooks/connect_four_analysis.ipynb)** · **[Original class project](notebooks/original_class_project.ipynb)**

<!-- Replace the # in "Play against the AI" with your Streamlit Community Cloud link once deployed. -->

## Highlights

| | Result |
|---|---|
| Faster engine | The same minimax search runs **20–23× faster** after rewriting the board representation |
| Alpha-beta pruning + move ordering | **26× fewer** positions searched at depth 6, with identical results to minimax |
| Same time budget (50 ms/move) | Alpha-beta with ordering searches **1.3 moves deeper** and scores **66%** against minimax |
| New evaluation function | Scores **69%** (depth 2) and **64%** (depth 4) against the original, 150 games each |
| Heuristic vs. depth | The new heuristic at depth 2 matches the old enhanced heuristic at depth 4 using **~1/10 of the time** |
| Tournament | Advanced heuristic at depth 6 wins a 9-agent round robin with **83%**, beating every opponent |

## Background

This started as my final project for an AI course: a minimax Connect Four player tested at depths 1–4 with two evaluation functions against random and greedy opponents (370 games). This version asks harder questions:

1. How much work does alpha-beta pruning save, and does that turn into wins when time is limited?
2. Which parts of an evaluation function actually make the AI stronger?
3. How do search depth and evaluation quality trade off against computational cost?

## Results

### 1. A faster engine

Before changing the algorithm, I rewrote the board as a flat list and placed and removed pieces in place rather than copying the board for every move. Plain minimax now processes a position in about 20 µs instead of about 425 µs.

![Implementation speed](results/figures/implementation_speed.png)

### 2. Alpha-beta pruning and move ordering

Alpha-beta pruning skips branches that can't change the final decision. Searching center columns first finds strong moves earlier, which lets it skip even more. On 30 random mid-game positions, all three methods returned **exactly the same score at every depth**. Only the amount of work changed:

| Depth | Minimax | Alpha-beta | Alpha-beta + ordering | Reduction |
|---|---|---|---|---|
| 4 | 2,679 | 755 | 419 | 6× |
| 5 | 18,050 | 3,158 | 1,367 | 13× |
| 6 | 120,803 | 11,886 | 4,598 | 26× |

*Average positions searched per move.*

![Positions searched](results/figures/search_nodes.png)

At a fixed depth, alpha-beta plays the same moves as minimax, so its win rate is identical. The fair test is to give each method **the same time per move** and let iterative deepening search as deep as it can:

![Equal time budget](results/figures/equal_time.png)

With 50 ms per move, minimax averaged depth 3.8 and alpha-beta with ordering averaged 5.1. That extra depth was worth a 66% score over 80 games.

### 3. Evaluation function ablation

The evaluation function is built from independent features, so each one can be added or removed and tested on its own. Every variant played 150 games (75 random openings, both colors) against the original evaluation at the same depth.

| Feature | Idea |
|---|---|
| `windows` | Original scoring of every group of 4 cells |
| `center` | Bonus for pieces in the center column |
| `block` | Penalty for each immediate opponent win (from the original enhanced version) |
| `symmetric` | Opponent's shapes count against you as much as yours count for you |
| `tempo` | Knows whose turn it is at the end of the search, which also detects double threats |
| `parity` | Rewards threats on the rows that favor each player late in the game |

![Heuristic ablation](results/figures/heuristic_ablation.png)

- The original project's **enhanced heuristic was not measurably stronger than the original** (48% at both depths). The ablation is what revealed this; the original experiments only compared against random and greedy players, which both versions beat easily.
- **Tempo** was the most valuable single feature. The original evaluation scored a position the same whether or not the side to move could win immediately.
- The combined **advanced** heuristic scored **69%** at depth 2 and **64%** at depth 4.
- Margins of error are about ±8 percentage points, so differences of a few points between variants are not meaningful.

### 4. Round-robin tournament

Nine agents, every pairing played on 25 random openings with colors swapped (50 games per pairing, 1,800 games total).

![Tournament](results/figures/tournament_heatmap.png)

![Strength vs cost](results/figures/strength_vs_cost.png)

Depth is the biggest factor, but evaluation quality can stand in for it: the advanced heuristic at depth 2 (62%, 0.5 ms per move) matched the enhanced heuristic at depth 4 (62%, 5 ms per move).

### 5. Baselines

Against random and greedy opponents (100 games per point), every configuration wins 98–100% from depth 2 onward. At depth 1 against greedy, the original heuristic wins only 52% because it can't see the opponent's next-move win; the advanced heuristic's tempo feature catches it and wins 95%.

![Depth sweep](results/figures/depth_sweep.png)

## Methodology

- **Random openings.** Search agents are deterministic: two of them starting from an empty board would play the identical game every time. Every game starts from a random 3- or 4-move opening, skipping openings where someone can already win.
- **Both colors.** Each opening is played twice with the agents swapping who moves first, which cancels out first-player advantage and lopsided openings.
- **Score** counts a win as 1 and a draw as 0.5. Error bars are approximate 95% confidence intervals.
- **Correctness tests** check the rules, check that the refactored evaluation functions give identical scores to the original notebook code on hundreds of random positions, and check that alpha-beta returns exactly the same move and score as minimax.
- Times were measured on a single CPU core. Absolute times will vary by machine; the ratios between methods should hold.

## Limitations and next steps

- All search opponents use the same basic approach. Comparing against a perfect Connect Four solver would show how far these agents are from optimal play.
- Feature weights were set by hand. They could be tuned automatically, for example by having versions with different weights play each other.
- A transposition table (caching positions already searched) and a bitboard representation would make the search considerably faster.

## Project structure

```
connect_four/
    game.py          Rules, board representation, win detection
    heuristics.py    Evaluation features and presets (original, enhanced, advanced)
    search.py        Minimax, alpha-beta, move ordering, iterative deepening
    agents.py        Random, Greedy and search-based players
    tournament.py    Random openings, matches, round robins, summaries
experiments/
    run_experiments.py   Runs all six experiments (resumable)
    make_figures.py      Builds the tables and figures from raw results
    original_notebook.py The original class project code, for comparison and tests
results/
    raw/        Game-by-game data from every experiment
    tables/     Summary tables
    figures/    Charts used in this README
notebooks/
    connect_four_analysis.ipynb   Walkthrough of the results
    original_class_project.ipynb  The original course project
tests/          38 tests (pytest)
app.py          Streamlit app for playing against the AI
```

## Running it

```bash
pip install -r requirements.txt   # Python 3.10 or newer

# Play against the AI in your browser
streamlit run app.py

# Run the tests
pytest

# Re-run the experiments (results are cached; delete results/raw/ to start fresh)
python -m experiments.run_experiments            # everything, about 20 minutes on one CPU core
python -m experiments.run_experiments --only e3  # one experiment
python -m experiments.run_experiments --quick    # fast smoke test

# Rebuild the tables and figures
python -m experiments.make_figures
```

### Deploying the app

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app**.
3. Select the repository and set the main file to `app.py`.
4. Put the resulting link in the "Play against the AI" link at the top of this README and on your portfolio.

## Author

Pranav Thamil

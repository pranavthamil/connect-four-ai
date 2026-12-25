from connect_four.agents import RandomAgent, GreedyAgent, SearchAgent
from connect_four.tournament import random_openings, play_game, play_match, round_robin, standings, summarize
from connect_four.game import create_board, drop_piece, winning_columns, opponent


def test_openings_are_distinct_and_undecided():
    openings = random_openings(30, plies=4, seed=1)
    assert len({tuple(o) for o in openings}) == 30
    for moves in openings:
        board, player = create_board(), 1
        for col in moves:
            drop_piece(board, col, player)
            player = opponent(player)
        assert not winning_columns(board, player)


def test_game_ends_with_valid_result():
    g = play_game(RandomAgent(seed=1), RandomAgent(seed=2))
    assert g["winner"] in (0, 1, 2)
    assert 7 <= g["num_moves"] <= 42


def test_match_plays_both_colors():
    df = play_match(SearchAgent(depth=2), GreedyAgent(seed=0), random_openings(3, seed=2))
    assert len(df) == 6
    assert df["agent_first"].sum() == 3


def test_search_agent_beats_random():
    df = play_match(SearchAgent(depth=3), RandomAgent(seed=0), random_openings(5, seed=3))
    assert summarize(df)["win_rate"].iloc[0] >= 90


def test_standings_counts_every_game_twice():
    agents = [RandomAgent(seed=0), GreedyAgent(seed=0), SearchAgent(depth=2)]
    games = round_robin(agents, random_openings(2, seed=4), progress=False)
    table = standings(games)
    assert table["games"].sum() == 2 * len(games)
    assert table.iloc[0]["agent"] == "AB-enhanced-d2"

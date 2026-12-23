import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def test_app_plays_a_move():
    at = streamlit_testing.AppTest.from_file("../app.py", default_timeout=30)
    at.run()
    assert not at.exception
    at.button(key="drop3").click().run()
    assert not at.exception
    board = at.session_state.board
    assert board.count(1) == 1 and board.count(2) == 1  # human moved, AI replied


def test_ai_moves_first_when_selected():
    at = streamlit_testing.AppTest.from_file("../app.py", default_timeout=30)
    at.run()
    first = [r for r in at.radio if r.label == "Who moves first?"][0]
    first.set_value("AI").run()
    assert not at.exception
    board = at.session_state.board
    assert board.count(1) == 1 and board.count(2) == 0  # AI played first as player 1


def test_second_game_with_analysis():
    """Regression test: play, start a new game with column analysis on, play again."""
    at = streamlit_testing.AppTest.from_file("../app.py", default_timeout=60)
    at.run()
    at.button(key="drop3").click().run()
    [c for c in at.checkbox if "evaluation" in c.label][0].check().run()
    [b for b in at.button if b.label == "New game"][0].click().run()
    assert not at.exception
    at.button(key="drop2").click().run()
    assert not at.exception
    assert at.session_state.analysis

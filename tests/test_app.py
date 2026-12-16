from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_home_navigation_and_live_arena_move():
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not any("data:image/gif;base64," in markdown.value for markdown in app.markdown)

    app.button(key="home_chip_LiveArena").click().run()

    assert app.session_state["nav"] == "Live Arena"
    assert app.radio(key="nav_radio").value == "Live Arena"

    move_buttons = {
        button.label
        for button in app.button
        if (button.key or "").startswith("move_chip_")
    }
    assert move_buttons == {"Rock", "Paper", "Scissors"}

    model_select = app.selectbox(key="arena_agent_select")
    decayed_model = "Decayed Markov model (γ=0.90)"
    assert decayed_model in model_select.options
    model_select.set_value(decayed_model).run()
    assert app.session_state["arena_agent"].gamma == 0.90

    app.button(key="move_chip_rock").click().run()
    assert len(app.session_state["arena_history"]) == 1


def test_model_brain_guides_user_when_no_data_exists():
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    app.radio(key="nav_radio").set_value("Model Brain").run()

    assert any("There is no match data to inspect yet" in info.value for info in app.info)
    assert {button.label for button in app.button} >= {
        "Go to Live Arena",
        "Go to Benchmarks",
    }


def test_benchmark_shows_adaptation_and_exports_run_settings():
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    app.session_state["bench_rounds_slider"] = 50
    app.session_state["bench_seeds_slider"] = 1
    app.session_state["bench_switch_slider"] = 10
    app.session_state["bench_agents_select"] = ["First-order Markov model"]

    app.radio(key="nav_radio").set_value("Benchmarks").run()

    assert not app.exception
    results = app.session_state["sim_results"]
    assert results["rounds_per_match"].eq(50).all()
    assert results["switch_round"].eq(10).all()
    assert {"agent_rng_seed", "opponent_rng_seed"}.issubset(results.columns)
    assert any("Post-switch adaptation" in markdown.value for markdown in app.markdown)
    assert any(
        "Download Adaptation Summary (CSV)" in button.label
        for button in app.get("download_button")
    )


def test_model_brain_replays_one_benchmark_seed():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    app.session_state["bench_rounds_slider"] = 50
    app.session_state["bench_seeds_slider"] = 3
    app.session_state["bench_switch_slider"] = 20
    app.session_state["bench_agents_select"] = ["First-order Markov model"]
    app.radio(key="nav_radio").set_value("Benchmarks").run()
    assert not app.exception

    app.radio(key="nav_radio").set_value("Model Brain").run()
    assert not app.exception

    seed_box = app.selectbox(key="brain_seed")
    assert seed_box.options == ["0", "1", "2"]
    seed_box.set_value(2).run()
    assert not app.exception

    captions = [caption.value for caption in app.caption]
    # 50 moves from one match, not 150 chained across all three seeds.
    assert any("seed 2 of 3" in text and "50 observed moves" in text for text in captions)

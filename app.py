"""Streamlit interactive demo dashboard for Adaptive RPS Agent (CSE440)."""
from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from adaptive_rps.experiment import (
    DEFAULT_AGENT_FACTORIES,
    evaluate_adaptation,
    match_opponent_moves,
    run_experiments,
    summarize,
    summarize_adaptation,
)
from adaptive_rps.game import Move, outcome
from adaptive_rps.models import (
    DecayMarkovAgent,
    FrequencyAgent,
    Markov2Agent,
    MarkovAgent,
    RandomAgent,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

FONT_LINK = (
    "https://fonts.googleapis.com/css2?"
    "family=Silkscreen:wght@400;700&"
    "family=Space+Mono:wght@400;700&display=swap"
)

_favicon_path = ASSETS_DIR / "favicon.jpg"
_favicon = str(_favicon_path) if _favicon_path.is_file() else "✊"

st.set_page_config(
    page_title="Adaptive RPS Agent",
    page_icon=_favicon,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global styling — only Space Mono + Silkscreen.
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <link href="{FONT_LINK}" rel="stylesheet">
    <style>
    html, body, .stApp, .stMarkdown, .stMarkdown p,
    .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
    .stMarkdown h4, .stMarkdown h5, .stMarkdown h6,
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] label,
    div.stButton > button {{
        font-family: 'Space Mono', monospace !important;
    }}
    .stMarkdown p, .stMarkdown li {{
        overflow-wrap: anywhere;
    }}
    .home-intro img {{
        display: block;
        width: 80%;
        max-width: 960px;
        height: auto;
        margin: 20px auto;
        border: 2px solid #111111;
        box-shadow: 4px 4px 0 #111111;
    }}
    h1, h2, h3, .hero-title {{
        font-family: 'Silkscreen', 'Space Mono', monospace !important;
        letter-spacing: 1px;
    }}
    [data-testid="stMetric"] {{
        border: 2px solid #111111;
        border-top: 3px solid #D62B26;
        border-radius: 0;
        padding: 12px 16px;
        box-shadow: 3px 3px 0 #111111;
        background: #FFFFFF;
    }}

    /* --- Generic Buttons (Reset, Move Chips, Nav Chips) --- */
    div.stButton > button {{
        border-radius: 0;
        border: 2px solid #111111;
        box-shadow: 3px 3px 0 #111111;
        transition: transform .12s ease, box-shadow .12s ease, background-color .12s ease;
        background-color: #FFFFFF;
        color: #111111;
        text-align: left;
        justify-content: flex-start;
    }}
    div.stButton > button:hover {{
        transform: translate(-1px, -1px);
        box-shadow: 4px 4px 0 #111111;
        border-color: #D62B26;
        color: #D62B26;
        background-color: #FFFFFF;
    }}
    div.stButton > button:active {{
        transform: translate(2px, 2px);
        box-shadow: 1px 1px 0 #111111;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Move presentation helpers
# ---------------------------------------------------------------------------
MOVE_ASSET = {"rock": "rock.png", "paper": "paper.png", "scissors": "scissor.png"}
MOVE_LABEL = {"rock": "Rock", "paper": "Paper", "scissors": "Scissors"}
MOVE_ORDER = ["rock", "paper", "scissors"]


def _img_b64(name: str) -> str | None:
    path = ASSETS_DIR / name
    if not path.is_file():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


@st.cache_data(show_spinner=False)
def _cached_b64(name: str) -> str | None:
    return _img_b64(name)


def _data_uri(name: str) -> str:
    b64 = _cached_b64(name)
    mime_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
    return f"data:{mime_type};base64,{b64}" if b64 else ""


# ---------------------------------------------------------------------------
# Hero renderer
# ---------------------------------------------------------------------------
HERO_TEMPLATE = """
<link href="FONT_LINK_PLACEHOLDER" rel="stylesheet">
<div class="stage">
  <div class="hands">
    <img class="hand h-rock" src="ROCK_PLACEHOLDER" alt="Rock">
    <img class="hand h-paper" src="PAPER_PLACEHOLDER" alt="Paper">
    <img class="hand h-scissors" src="SCISSORS_PLACEHOLDER" alt="Scissors">
  </div>
  <h1 class="title">Adaptive<br>RPS Agent</h1>
  <p class="sub">A repeatable demo showing how AI models spot patterns and adapt when conditions change.</p>
</div>

<style>
  body { margin: 0; background: transparent; font-family: 'Space Mono', monospace; }
  .stage {
    background: #D62B26; color: #FFFFFF;
    padding: 36px 44px 44px; box-sizing: border-box; min-height: 460px;
    border: 2px solid #111111; box-shadow: 6px 6px 0 #111111;
  }
  .hands { display: flex; align-items: center; gap: 28px; height: 200px; }
  .hand {
    width: 140px; height: auto; opacity: 0;
    transform: translateY(40px) scale(0.85);
    filter: drop-shadow(6px 8px 0 rgba(0,0,0,0.25));
  }
  .h-rock     { animation: reveal .6s ease-out .3s forwards, shake .5s ease-in-out 1.2s 2; }
  .h-paper    { animation: reveal .6s ease-out 1.1s forwards, shake .5s ease-in-out 2.0s 2; }
  .h-scissors { animation: reveal .6s ease-out 1.9s forwards, shake .5s ease-in-out 2.8s 2; }
  @keyframes reveal { to { opacity: 1; transform: translateY(0) scale(1); } }
  @keyframes shake {
    0%, 100% { transform: translateY(0) rotate(0deg); }
    25%      { transform: translateY(-14px) rotate(-6deg); }
    75%      { transform: translateY(6px) rotate(6deg); }
  }
  .title {
    font-family: 'Silkscreen', 'Space Mono', monospace;
    font-size: clamp(2.2rem, 5.5vw, 4rem);
    line-height: 1.05; margin: 36px 0 16px; font-weight: 700; letter-spacing: 1px;
  }
  .sub { font-size: 1rem; max-width: 560px; margin: 0; line-height: 1.5; }
  @media (prefers-reduced-motion: reduce) {
    .hand { animation: none !important; opacity: 1 !important; transform: none !important; }
  }
</style>
"""


def render_hero() -> None:
    html = (
        HERO_TEMPLATE
        .replace("FONT_LINK_PLACEHOLDER", FONT_LINK)
        .replace("ROCK_PLACEHOLDER", _data_uri("rock.png"))
        .replace("PAPER_PLACEHOLDER", _data_uri("paper.png"))
        .replace("SCISSORS_PLACEHOLDER", _data_uri("scissor.png"))
    )
    components.html(html, height=520)


# ---------------------------------------------------------------------------
# Navigation state — decoupled from the radio widget key.
# ---------------------------------------------------------------------------
PAGES = ["Home", "Live Arena", "Benchmarks", "Model Brain", "Theory"]

if "nav" not in st.session_state:
    st.session_state.nav = "Home"
if "nav_radio" not in st.session_state:
    st.session_state.nav_radio = st.session_state.nav


def _on_nav_change() -> None:
    st.session_state.nav = st.session_state["nav_radio"]


def goto(page: str) -> None:
    st.session_state.nav = page
    st.session_state.nav_radio = page


# ---------------------------------------------------------------------------
# Live Arena helpers
# ---------------------------------------------------------------------------
def init_arena_agent(agent_choice: str, seed: int = 42):
    if agent_choice == "Decayed Markov model (γ=0.85)":
        return DecayMarkovAgent(seed=seed, gamma=0.85)
    if agent_choice == "Second-order Markov model":
        return Markov2Agent(seed=seed)
    if agent_choice == "First-order Markov model":
        return MarkovAgent(seed=seed)
    if agent_choice == "Frequency model":
        return FrequencyAgent(seed=seed)
    return RandomAgent(seed=seed)


def play_round(user_move: Move) -> None:
    agent = st.session_state.arena_agent
    history = st.session_state.arena_history
    obs_history = [h["human_move"] for h in history]

    ai_move, predicted = agent.choose(obs_history)
    round_outcome = outcome(ai_move, user_move)

    if round_outcome == "win":
        result_str = "AI Win"
    elif round_outcome == "loss":
        result_str = "Human Win"
    else:
        result_str = "Draw"

    agent.observe(user_move)

    round_data = {
        "round": len(history) + 1,
        "human_move": user_move,
        "ai_move": ai_move,
        "predicted": predicted,
        "result": result_str,
    }
    st.session_state.arena_history.append(round_data)
    st.session_state.last_round_info = round_data


def render_move_belief(probabilities: dict[Move, float]) -> None:
    belief_df = pd.DataFrame({
        "Move": [MOVE_LABEL[move] for move in MOVE_ORDER],
        "Probability": [probabilities[move] for move in MOVE_ORDER],
    })
    chart = (
        alt.Chart(belief_df)
        .mark_bar()
        .encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), title="Probability"),
            y=alt.Y("Move:N", sort=None, title=""),
            color=alt.Color("Move:N", legend=None, scale=alt.Scale(
                domain=[MOVE_LABEL[move] for move in MOVE_ORDER],
                range=["#D62B26", "#222222", "#777777"],
            )),
            tooltip=["Move", alt.Tooltip("Probability:Q", format=".1%")],
        )
    )
    st.altair_chart(chart, use_container_width=True)


# ---------------------------------------------------------------------------
# Benchmark defaults & signature helpers
# ---------------------------------------------------------------------------
BENCH_DEFAULTS = {
    "bench_rounds_slider": 250,
    "bench_seeds_slider": 5,
    "bench_switch_slider": 125,
    "bench_agents_select": [name for name, _ in DEFAULT_AGENT_FACTORIES],
    "bench_opponent": "Strategy switch",
}


def _apply_bench_defaults_initial() -> None:
    """Seed the widget keys with defaults on first visit to the Benchmarks page."""
    for key, value in BENCH_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_benchmark_defaults() -> None:
    """Callback: snap all benchmark widgets to defaults and force a re-run."""
    for key, value in BENCH_DEFAULTS.items():
        st.session_state[key] = value
    st.session_state.pop("sim_results", None)
    st.session_state.pop("sim_signature", None)


def _bench_signature(rounds, seeds, switch_round, agents) -> tuple:
    return (rounds, seeds, switch_round, tuple(sorted(agents)))


def _default_opponent_for(opp_list: list[str]) -> str:
    if "Strategy switch" in opp_list:
        return "Strategy switch"
    if "Win-Stay, Lose-Shift" in opp_list:
        return "Win-Stay, Lose-Shift"
    return opp_list[0] if opp_list else ""


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Adaptive RPS")
    st.radio(
        "Navigate",
        PAGES,
        key="nav_radio",
        on_change=_on_nav_change,
        label_visibility="collapsed",
    )

    all_agent_names = [name for name, _ in DEFAULT_AGENT_FACTORIES]

    if st.session_state.nav == "Benchmarks":
        _apply_bench_defaults_initial()
        st.markdown("### Benchmark settings")
        rounds = st.slider(
            "Rounds per match",
            min_value=50, max_value=800, step=50,
            key="bench_rounds_slider",
        )
        seeds = st.slider(
            "Independent seeds",
            min_value=1, max_value=20,
            key="bench_seeds_slider",
        )
        switch_round = st.slider(
            "Strategy switch round",
            min_value=10,
            max_value=rounds - 1,
            step=10,
            key="bench_switch_slider",
        )
        selected_agents = st.multiselect(
            "Agent models",
            options=all_agent_names,
            key="bench_agents_select",
        )
        col_run, col_reset = st.columns([2, 1])
        with col_run:
            run_sim = st.button(
                "Run benchmark",
                type="primary",
                use_container_width=True,
                disabled=not selected_agents,
                key="run_benchmark",
            )
        with col_reset:
            st.button(
                "Reset",
                use_container_width=True,
                key="reset_benchmark",
                on_click=reset_benchmark_defaults,
            )
    else:
        rounds = st.session_state.get("bench_rounds_slider", 250)
        seeds = st.session_state.get("bench_seeds_slider", 5)
        switch_round = st.session_state.get("bench_switch_slider", 125)
        selected_agents = st.session_state.get("bench_agents_select", all_agent_names)
        run_sim = False


AGENT_CHART_COLORS = ["#D62B26", "#222222", "#777777", "#EF8B86", "#B85C58"]
active_page = st.session_state.nav


# ---------------------------------------------------------------------------
# HOME
# ---------------------------------------------------------------------------
if active_page == "Home":
    render_hero()

    st.markdown("### Explore the lab")
    cols = st.columns(4)
    links = [
        ("LiveArena", "Live Arena", "Play a match"),
        ("Benchmarks", "Benchmarks", "Compare agents"),
        ("ModelBrain", "Model Brain", "See AI patterns"),
        ("Theory", "Theory", "Learn the basics"),
    ]
    for col, (slug, page, label) in zip(cols, links):
        with col:
            st.button(
                label,
                key=f"home_chip_{slug}",
                use_container_width=True,
                on_click=goto,
                args=(page,),
                help=None,
            )

    intro_image = _data_uri("intro.gif")
    if intro_image:
        st.markdown(
            "<div class='home-intro'>"
            f"<img src='{intro_image}' alt='Adaptive RPS Agent introduction'>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.info(
        "Start with **Live Arena** to play. Choose **Benchmarks** to run repeatable "
        "experiments; the benchmark settings appear in the sidebar."
    )


# ---------------------------------------------------------------------------
# LIVE ARENA
# ---------------------------------------------------------------------------
elif active_page == "Live Arena":
    st.subheader("Play Against the Adaptive AI")
    st.caption("Play a few rounds and watch the agent update its belief about your next move.")

    col_model, col_reset = st.columns([3, 1])
    with col_model:
        arena_agent_name = st.selectbox(
            "Choose AI Opponent Model",
            options=[
                "First-order Markov model",
                "Decayed Markov model (γ=0.85)",
                "Second-order Markov model",
                "Frequency model",
                "Random baseline",
            ],
            index=0,
            key="arena_agent_select",
        )
    with col_reset:
        st.write("")
        st.write("")
        if st.button("Reset Match", use_container_width=True):
            st.session_state.arena_history = []
            st.session_state.arena_agent = init_arena_agent(arena_agent_name)
            st.session_state.last_round_info = None
            st.rerun()

    if "arena_history" not in st.session_state:
        st.session_state.arena_history = []
    if "arena_agent" not in st.session_state or st.session_state.get("current_arena_agent_name") != arena_agent_name:
        st.session_state.arena_agent = init_arena_agent(arena_agent_name)
        st.session_state.current_arena_agent_name = arena_agent_name
        st.session_state.arena_history = []
        st.session_state.last_round_info = None

    history = st.session_state.arena_history
    human_wins = sum(1 for h in history if h["result"] == "Human Win")
    ai_wins = sum(1 for h in history if h["result"] == "AI Win")
    draws = sum(1 for h in history if h["result"] == "Draw")
    total_rounds = len(history)
    ai_win_rate = (ai_wins / total_rounds) if total_rounds > 0 else 0.0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rounds Played", total_rounds)
    m2.metric("Human Wins", human_wins)
    m3.metric("AI Wins", ai_wins)
    m4.metric("Draws", draws)
    m5.metric("AI Win Rate", f"{ai_win_rate:.1%}")

    st.markdown("---")

    st.markdown("### Choose your move:")
    st.caption("Tap or click a hand to play that move.")

    b1, b2, b3 = st.columns(3)
    image_styles = []
    for move in MOVE_ORDER:
        image_uri = _data_uri(MOVE_ASSET[move])
        if image_uri:
            image_styles.append(
                f".st-key-move_chip_{move} button {{ background-image: url('{image_uri}'); }}"
            )
    if image_styles:
        st.markdown(f"<style>{''.join(image_styles)}</style>", unsafe_allow_html=True)

    for col, m in zip((b1, b2, b3), MOVE_ORDER):
        with col:
            st.button(
                MOVE_LABEL[m],
                key=f"move_chip_{m}",
                use_container_width=True,
                on_click=play_round,
                args=(m,),
            )

    last_info = st.session_state.get("last_round_info")
    if last_info:
        r_num = last_info["round"]
        h_m = MOVE_LABEL[last_info["human_move"]]
        a_m = MOVE_LABEL[last_info["ai_move"]]
        res = last_info["result"]
        pred = MOVE_LABEL[last_info["predicted"]] if last_info["predicted"] else "None (exploring)"

        if res == "Human Win":
            st.success(f"**Round {r_num}: You Won!** You played {h_m} and AI played {a_m}.")
        elif res == "AI Win":
            st.error(f"**Round {r_num}: AI Won!** AI played {a_m} which counters your {h_m}.")
        else:
            st.warning(f"**Round {r_num}: Draw!** Both played {h_m}.")

        agent = st.session_state.arena_agent
        if hasattr(agent, "get_next_move_probabilities"):
            probs = agent.get_next_move_probabilities()
            prob_df = pd.DataFrame([
                {"Move": MOVE_LABEL["rock"], "Probability": probs.get("rock", 0.0)},
                {"Move": MOVE_LABEL["paper"], "Probability": probs.get("paper", 0.0)},
                {"Move": MOVE_LABEL["scissors"], "Probability": probs.get("scissors", 0.0)},
            ])

            col_chart, col_exp = st.columns([3, 2])
            with col_chart:
                st.markdown("#### AI Belief: Predicted Probability of Your Next Move")
                prob_chart = (
                    alt.Chart(prob_df)
                    .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, height=22)
                    .encode(
                        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
                        y=alt.Y("Move:N", sort=None, title=""),
                        color=alt.Color("Move:N", legend=None, scale=alt.Scale(
                            domain=["Rock", "Paper", "Scissors"],
                            range=["#D62B26", "#222222", "#777777"],
                        )),
                        tooltip=["Move", alt.Tooltip("Probability:Q", format=".1%")],
                    )
                    .properties(height=160)
                )
                st.altair_chart(prob_chart, use_container_width=True)

            with col_exp:
                st.markdown("#### AI Thought Process")
                st.info(
                    f"**Predicted Human Move:** {pred}\n\n"
                    f"**AI Strategy:** Countered with {a_m}.\n\n"
                    f"*As rounds increase, the Markov transition table converges toward your habitual transition probabilities.*"
                )

    if history:
        with st.expander("Round History (Last 10 Rounds)", expanded=False):
            disp_history = pd.DataFrame(history[-10:][::-1]).copy()
            disp_history["human_move"] = disp_history["human_move"].map(MOVE_LABEL)
            disp_history["ai_move"] = disp_history["ai_move"].map(MOVE_LABEL)
            disp_history["predicted"] = disp_history["predicted"].map(lambda p: MOVE_LABEL.get(p, "None"))
            disp_history.columns = ["Round", "Your Move", "AI Move", "AI Predicted", "Result"]
            st.dataframe(disp_history, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# BENCHMARKS
# ---------------------------------------------------------------------------
elif active_page == "Benchmarks":
    st.subheader("Controlled Benchmark Experiments")
    st.caption("Repeated trials across controlled stationary and non-stationary opponents.")

    if not selected_agents:
        st.info("Select at least one agent in the Benchmark settings section of the sidebar.")
        st.stop()

    current_signature = _bench_signature(rounds, seeds, switch_round, selected_agents)

    if (
        run_sim
        or "sim_results" not in st.session_state
        or "switch_round" not in st.session_state.sim_results.columns
    ):
        with st.spinner("Running Monte Carlo experiments across random seeds..."):
            st.session_state.sim_results = run_experiments(
                rounds=rounds,
                seeds=seeds,
                switch_round=min(switch_round, rounds - 1),
                selected_agents=selected_agents,
            )
            st.session_state.sim_signature = current_signature

    results = st.session_state.sim_results
    recorded_switch_round = int(results["switch_round"].iloc[0])
    summary = summarize(results)
    results_signature = st.session_state.get("sim_signature")
    is_stale = results_signature != current_signature

    if is_stale:
        st.warning(
            "Settings changed since these results were generated. "
            "Press **Run benchmark** in the sidebar to refresh, or **Reset** to return to defaults."
        )

    st.markdown("### Performance dynamics")
    st.caption(
        "Choose an opponent below to compare model learning curves. "
        "The shaded region shows one standard deviation across seeds."
        + (
            " With a single seed there is no variability to measure, so no band is drawn."
            if results["seed"].nunique() < 2
            else ""
        )
    )

    opp_list = sorted(results["opponent"].unique())
    if "bench_opponent" not in st.session_state or st.session_state["bench_opponent"] not in opp_list:
        st.session_state["bench_opponent"] = _default_opponent_for(opp_list)

    if hasattr(st, "segmented_control"):
        selected_opp = st.segmented_control(
            "Opponent",
            opp_list,
            key="bench_opponent",
        )
    else:
        selected_opp = st.radio(
            "Opponent",
            opp_list,
            horizontal=True,
            key="bench_opponent",
        )

    if not selected_opp:
        st.info("Select an opponent above to see its learning curves.")
        st.stop()

    opponent_descriptions = {
        "Random": "Uniform random moves — no pattern to learn (33.3% ceiling).",
        "Cyclic": "Fixed loop Rock → Paper → Scissors — a strong first-order pattern.",
        "Biased": "Same move more often than not — the Frequency model's best case.",
        "Strategy switch": "Plays one distribution, then switches mid-run. See Theory §4.",
        "Win-Stay, Lose-Shift": "Repeats after a win/draw, switches after a loss. See Theory §5.",
    }
    st.caption(opponent_descriptions.get(selected_opp, ""))

    opp_df = results[results["opponent"] == selected_opp]

    curve = opp_df.groupby(["agent", "round"], as_index=False).agg(
        win_rate=("win_rate", "mean"),
        win_std=("win_rate", "std"),
        pred_acc=("prediction_accuracy", "mean"),
        pred_std=("prediction_accuracy", "std"),
    )
    curve["win_std"] = curve["win_std"].fillna(0)
    curve["win_min"] = (curve["win_rate"] - curve["win_std"]).clip(0, 1)
    curve["win_max"] = (curve["win_rate"] + curve["win_std"]).clip(0, 1)

    final_round = curve["round"].max()
    final_slice = curve[curve["round"] == final_round]
    best_row = final_slice.loc[final_slice["win_rate"].idxmax()] if not final_slice.empty else None

    mc1, mc2, mc3 = st.columns(3)
    if best_row is not None:
        mc1.metric("Best agent (final round)", best_row["agent"])
        mc2.metric("Its win rate", f"{best_row['win_rate']:.1%}")
    mc3.metric("Seeds × rounds simulated", f"{seeds * rounds:,}")

    st.markdown("#### Cumulative win rate (mean ± 1σ)")
    st.caption(
        f"Results: **{rounds}** rounds · **{seeds}** seeds · "
        f"switch at **{recorded_switch_round}**. "
        "Win rate is the fraction of rounds won; it is not the same as prediction accuracy."
    )

    base = alt.Chart(curve).encode(x=alt.X("round:Q", title="Round"))

    band = base.mark_area(opacity=0.12).encode(
        y=alt.Y("win_min:Q", title="Cumulative Win Rate", scale=alt.Scale(domain=[0, 1])),
        y2="win_max:Q",
        color=alt.Color(
            "agent:N",
            title="Agent",
            scale=alt.Scale(domain=all_agent_names, range=AGENT_CHART_COLORS),
        ),
    )
    line = base.mark_line().encode(
        y="win_rate:Q",
        color=alt.Color(
            "agent:N",
            title="Agent",
            scale=alt.Scale(domain=all_agent_names, range=AGENT_CHART_COLORS),
        ),
        tooltip=["agent:N", "round:Q", alt.Tooltip("win_rate:Q", format=".1%"), alt.Tooltip("win_std:Q", format=".1%")],
    )
    chart = band + line

    if selected_opp == "Strategy switch":
        rule_df = pd.DataFrame([{"switch": recorded_switch_round}])
        rule = alt.Chart(rule_df).mark_rule(color="#D62B26", strokeDash=[4, 4], strokeWidth=2).encode(x="switch:Q")
        chart = chart + rule

    if is_stale:
        st.markdown(
            "<style>.st-key-bench_chart { opacity: .4; filter: grayscale(.5); }</style>",
            unsafe_allow_html=True,
        )
    with st.container(key="bench_chart"):
        st.altair_chart(chart.interactive(), use_container_width=True)

    if selected_opp == "Strategy switch":
        adaptation = evaluate_adaptation(results, switch_round=recorded_switch_round)
        adaptation_summary = summarize_adaptation(adaptation)
        adaptation_display = adaptation_summary[
            [
                "agent",
                "mean_latency",
                "adaptation_success_rate",
                "mean_pre_win_rate",
                "mean_post_win_rate",
            ]
        ].rename(
            columns={
                "agent": "Agent",
                "mean_latency": "Mean adaptation latency (rounds)",
                "adaptation_success_rate": "Recovery rate",
                "mean_pre_win_rate": "Pre-switch win rate",
                "mean_post_win_rate": "Post-switch win rate",
            }
        )
        st.markdown("#### Post-switch adaptation")
        st.caption(
            "Recovery means reaching the configured rolling win-rate threshold and "
            "sustaining it for the required number of rounds. Latency averages successful seeds."
        )
        st.dataframe(
            adaptation_display.style.format(
                {
                    "Mean adaptation latency (rounds)": "{:.1f}",
                    "Recovery rate": "{:.1%}",
                    "Pre-switch win rate": "{:.1%}",
                    "Post-switch win rate": "{:.1%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            label="Download Adaptation Summary (CSV)",
            data=adaptation_display.to_csv(index=False).encode("utf-8"),
            file_name="rps_adaptation_summary.csv",
            mime="text/csv",
        )

    with st.expander("More details"):
        st.markdown("##### Prediction accuracy")
        st.caption("Accuracy is calculated only on rounds where the model made an explicit prediction.")
        pred_curve = curve[curve["pred_acc"].notna()]
        pred_chart = (
            alt.Chart(pred_curve)
            .mark_line()
            .encode(
                x=alt.X("round:Q", title="Round"),
                y=alt.Y("pred_acc:Q", title="Cumulative Prediction Accuracy", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "agent:N",
                    title="Agent",
                    scale=alt.Scale(domain=all_agent_names, range=AGENT_CHART_COLORS),
                ),
                tooltip=["agent:N", "round:Q", alt.Tooltip("pred_acc:Q", format=".1%")],
            )
            .interactive()
        )
        if selected_opp == "Strategy switch":
            rule_df = pd.DataFrame([{"switch": recorded_switch_round}])
            rule = alt.Chart(rule_df).mark_rule(color="#D62B26", strokeDash=[4, 4], strokeWidth=2).encode(x="switch:Q")
            pred_chart = pred_chart + rule
        st.altair_chart(pred_chart, use_container_width=True)

        st.markdown("##### Results table")
        st.caption(
            "ci95 columns are half-widths of a t-based 95% confidence interval for the mean "
            "across seeds. Std and ci95 are left empty (shown as None) when fewer than two "
            "seeds are available, because variability between seeds cannot be measured "
            "from one match. The random baseline makes no predictions, so its accuracy "
            "columns are empty too."
        )
        st.dataframe(
            summary.style.format(
                {
                    "mean_win_rate": "{:.1%}",
                    "std_win_rate": "{:.1%}",
                    "ci95_win_rate": "{:.1%}",
                    "mean_reward": "{:.3f}",
                    "std_reward": "{:.3f}",
                    "ci95_reward": "{:.3f}",
                    "mean_prediction_accuracy": "{:.1%}",
                    "std_prediction_accuracy": "{:.1%}",
                    "ci95_prediction_accuracy": "{:.1%}",
                },
            ),
            use_container_width=True,
            hide_index=True,
        )

        csv_data = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Round-Level Results + Run Settings (CSV)",
            data=csv_data,
            file_name="rps_experiment_results.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# MODEL BRAIN
# ---------------------------------------------------------------------------
elif active_page == "Model Brain":
    st.subheader("Model Brain")
    st.caption("Inspect patterns learned from your Live Arena match or a benchmark you ran.")

    arena_history = st.session_state.get("arena_history", [])
    benchmark_results = st.session_state.get("sim_results")
    available_sources = []
    if arena_history:
        available_sources.append("Live Arena")
    if benchmark_results is not None and not benchmark_results.empty:
        available_sources.append("Benchmark run")

    if not available_sources:
        st.info(
            "There is no match data to inspect yet. Play a few rounds in Live Arena or run a "
            "benchmark first, then return here to see what the models learned."
        )
        arena_col, benchmark_col = st.columns(2)
        with arena_col:
            st.button(
                "Go to Live Arena",
                key="brain_go_arena",
                use_container_width=True,
                on_click=goto,
                args=("Live Arena",),
            )
        with benchmark_col:
            st.button(
                "Go to Benchmarks",
                key="brain_go_benchmarks",
                use_container_width=True,
                on_click=goto,
                args=("Benchmarks",),
            )
        st.stop()

    brain_source = st.radio("Data source", available_sources, horizontal=True)
    if brain_source == "Live Arena":
        agent_to_inspect = st.session_state.arena_agent
        observed_moves = [round_data["human_move"] for round_data in arena_history]
        agent_name = st.session_state.get("current_arena_agent_name", "Live Arena agent")
        source_label = f"Live Arena · {agent_name}"
    else:
        benchmark_results = st.session_state.sim_results
        available_agents = sorted(benchmark_results["agent"].unique())
        agent_name = st.selectbox("Agent model", available_agents)
        agent_results = benchmark_results[benchmark_results["agent"] == agent_name]
        available_opponents = sorted(agent_results["opponent"].unique())
        opponent_name = st.selectbox("Opponent", available_opponents)
        opponent_results = agent_results[agent_results["opponent"] == opponent_name]
        # Each seed is a separate match. Replay exactly one: chaining several seeds'
        # moves would invent transitions between matches that never happened.
        available_seeds = sorted(int(seed) for seed in opponent_results["seed"].unique())
        if st.session_state.get("brain_seed") not in available_seeds:
            # A new benchmark run may have fewer seeds than the one last inspected.
            st.session_state.pop("brain_seed", None)
        selected_seed = st.selectbox(
            "Seed (one benchmark match)",
            available_seeds,
            key="brain_seed",
            help="Each seed is an independent match. The model is rebuilt from this match only.",
        )
        observed_moves = match_opponent_moves(
            benchmark_results, agent_name, opponent_name, selected_seed
        )
        seed_rows = opponent_results[opponent_results["seed"] == selected_seed]
        agent_rng_seed = (
            int(seed_rows["agent_rng_seed"].iloc[0])
            if "agent_rng_seed" in seed_rows.columns
            else 42
        )
        agent_factory = dict(DEFAULT_AGENT_FACTORIES)[agent_name]
        agent_to_inspect = agent_factory(agent_rng_seed)
        for observed_move in observed_moves:
            agent_to_inspect.observe(observed_move)
        source_label = (
            f"Benchmark · {agent_name} vs. {opponent_name} · seed {selected_seed} "
            f"of {len(available_seeds)}"
        )

    st.caption(f"{source_label} · {len(observed_moves)} observed moves")

    if agent_name == "Random baseline":
        st.info("The random baseline does not learn from move history, so it has no learned patterns to display.")
    elif hasattr(agent_to_inspect, "get_transition_probabilities"):
        trans_probs = agent_to_inspect.get_transition_probabilities()
        observed_previous = set(observed_moves[:-1])
        observed_previous_moves = [
            move for move in MOVE_ORDER if move in observed_previous
        ]

        if not observed_previous_moves:
            st.info("Play at least two rounds to create a move-to-move transition.")
            if observed_moves and hasattr(agent_to_inspect, "get_next_move_probabilities"):
                st.markdown("#### Current next-move belief")
                render_move_belief(agent_to_inspect.get_next_move_probabilities())
        else:
            matrix_rows = [
                {
                    "Previous Move": MOVE_LABEL[previous],
                    "Predicted Next Move": MOVE_LABEL[following],
                    "Probability": trans_probs[previous][following],
                }
                for previous in observed_previous_moves
                for following in MOVE_ORDER
            ]
            matrix_df = pd.DataFrame(matrix_rows)

            col_hmap, col_details = st.columns([3, 2])
            with col_hmap:
                st.markdown(r"#### Learned transitions $P(M_t \mid M_{t-1})$")
                base_h = alt.Chart(matrix_df).encode(
                    x=alt.X("Predicted Next Move:N", title="Next Move", sort=None),
                    y=alt.Y("Previous Move:N", title="Previous Move", sort=None),
                )
                heat = base_h.mark_rect().encode(
                    color=alt.Color(
                        "Probability:Q",
                        scale=alt.Scale(scheme="reds", domain=[0, 1]),
                        title="Probability",
                    ),
                    tooltip=[
                        "Previous Move",
                        "Predicted Next Move",
                        alt.Tooltip("Probability:Q", format=".1%"),
                    ],
                )
                text = base_h.mark_text(fontSize=14, fontWeight="bold").encode(
                    text=alt.Text("Probability:Q", format=".1%"),
                    color=alt.condition(alt.datum.Probability > 0.5, alt.value("white"), alt.value("black")),
                )
                st.altair_chart((heat + text).properties(height=260), use_container_width=True)

            with col_details:
                st.markdown("#### Inspect a move")
                selected_prev = st.selectbox(
                    "After this move:",
                    [MOVE_LABEL[move] for move in observed_previous_moves],
                )
                prev_key = next(move for move in observed_previous_moves if MOVE_LABEL[move] == selected_prev)
                row_probs = trans_probs[prev_key]
                for next_move in MOVE_ORDER:
                    probability = row_probs[next_move]
                    st.write(f"**{MOVE_LABEL[next_move]}:** {probability:.1%}")
                    st.progress(float(probability))
    elif hasattr(agent_to_inspect, "get_next_move_probabilities") and observed_moves:
        st.markdown("#### Current next-move belief")
        st.caption("Based on the moves recorded in the selected match or benchmark.")
        render_move_belief(agent_to_inspect.get_next_move_probabilities())


# ---------------------------------------------------------------------------
# THEORY
# ---------------------------------------------------------------------------
elif active_page == "Theory":
    st.subheader("How the Models Think")
    st.caption(
        "Plain-English explanations of the ideas behind this demo, with the underlying "
        "mathematics included for reference. Each section ends with something to try."
    )

    st.markdown("## 1. The ceiling: why you can't beat random")
    st.markdown(
        "If an opponent truly plays each move with equal probability and never learns, "
        "then no strategy — however clever — can do better than break even over time. "
        "That is not a limitation of this demo; it is a property of Rock-Paper-Scissors "
        "itself. The *Random baseline* opponent in the benchmark shows this ceiling."
    )
    st.markdown(
        "Formally, the unique mixed-strategy Nash equilibrium of zero-sum RPS is uniform:"
    )
    st.latex(r"\pi^* = \left(\tfrac{1}{3}, \tfrac{1}{3}, \tfrac{1}{3}\right)")
    st.markdown(
        "Against this distribution, no agent can exceed a 33.3% expected win rate or a "
        "positive expected reward."
    )
    st.markdown(
        "<div class='theory-try'><strong>Try it:</strong> In Benchmarks, select the "
        "<em>Random</em> opponent. Every model should settle near 33.3%.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("## 2. The Frequency model: betting on your favourite move")
    st.markdown(
        "The simplest opponent model just counts how often each move has appeared and "
        "predicts the most common one next. If you play Rock 60% of the time, it assumes "
        "you will play Rock again and counters with Paper."
    )
    st.latex(r"\hat{P}(M_t = m) = \frac{N(m)}{\sum_{m'} N(m')}")
    st.markdown(
        "This works against biased humans but fails against *patterns* — sequences where "
        "each move depends on the previous one (e.g. always cycling Rock → Paper → Scissors). "
        "Because the model ignores order, it only ever sees roughly equal counts."
    )
    st.markdown(
        "<div class='theory-try'><strong>Try it:</strong> In Live Arena, choose "
        "<em>Frequency model</em> and play Rock every round. It will notice quickly. Then "
        "alternate Rock–Paper–Scissors and watch its belief flatten out.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("## 3. Markov models: learning your habits round-to-round")
    st.markdown(
        "A Markov model asks a smarter question: *given what you played last round, what "
        "are you likely to play next?* It learns a 3×3 table of transition probabilities."
    )
    st.markdown("**First-order (k = 1)** — conditions only on the most recent move:")
    st.latex(r"\hat{P}(M_t = m \mid M_{t-1} = s) = \frac{N(s, m)}{\sum_{m'} N(s, m')}")
    st.markdown("**Second-order (k = 2)** — conditions on the last two moves:")
    st.latex(
        r"\hat{P}(M_t = m \mid M_{t-1} = s_1, M_{t-2} = s_2) = "
        r"\frac{N(s_2, s_1, m)}{\sum_{m'} N(s_2, s_1, m')}"
    )
    st.markdown(
        "The first-order model catches simple loops (always cycle). The second-order model "
        "catches longer habits (\"after two Rocks I switch to Paper\"). The second-order "
        "model falls back to first-order, then to overall counts, when it hasn't seen "
        "enough history for a confident prediction."
    )
    st.markdown(
        "<div class='theory-try'><strong>Try it:</strong> Play the Live Arena with the "
        "<em>First-order Markov model</em> and follow a pattern like Rock, Rock, Paper, "
        "Rock, Rock, Paper. After a dozen rounds, open the <em>Model Brain</em> page to see "
        "the transition matrix it built.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("## 4. Concept drift: keeping up when habits change")
    st.markdown(
        "Real players change strategy mid-game. A plain Markov model averages over *every* "
        "round it has ever seen, so if you play 100 rounds of Paper and then switch to Rock, "
        "the model keeps expecting Paper long after you have moved on."
    )
    st.markdown(
        "The **decayed Markov model** fixes this by multiplying the count of every past "
        "observation by a discount factor γ before adding each new one:"
    )
    st.latex(
        r"N_t(s, m) = \gamma \cdot N_{t-1}(s, m) + \mathbb{I}(M_{t-1} = s,\, M_t = m)"
    )
    st.markdown(
        "With γ = 0.90, an observation from 30 rounds ago carries only about 4% of its "
        "original weight (0.90³⁰ ≈ 0.042) — effectively forgotten. The model adapts to "
        "your new habits within a few dozen rounds instead of never."
    )
    st.markdown(
        "<div class='theory-try'><strong>Try it:</strong> In Benchmarks, choose the "
        "<em>Strategy switch</em> opponent and look at the red dashed line. The plain "
        "Markov model dips and slowly recovers; the decayed Markov model recovers much "
        "faster.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown("## 5. Win-Stay, Lose-Shift: a simple model of human stubbornness")
    st.markdown(
        "This opponent starts with a random move. After each round it looks at the result: "
        "if it won or drew, it **repeats** the same move; if it lost, it **switches** to "
        "one of the other two moves. The behaviour is entirely outcome-driven — a "
        "reasonable first approximation for how humans play RPS."
    )
    st.markdown(
        "Because WSLS reactions depend on the *previous round's result*, plain frequency "
        "counting does poorly against it. Markov-style models do better because they can "
        "learn the outcome-to-next-move pattern."
    )
    st.markdown(
        "<div class='theory-try'><strong>Try it:</strong> In Benchmarks, select the "
        "<em>Win-Stay, Lose-Shift</em> opponent and compare the models. The winning model "
        "should adapt more quickly — it is exploiting your last outcome, not just your last "
        "move.</div>",
        unsafe_allow_html=True,
    )
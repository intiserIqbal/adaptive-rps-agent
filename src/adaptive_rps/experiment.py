"""Simulation and metrics for comparing agents against controlled opponents."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_rps.game import Move, outcome
from adaptive_rps.models import (
    DecayMarkovAgent,
    FrequencyAgent,
    Markov2Agent,
    MarkovAgent,
    RandomAgent,
)
from adaptive_rps.opponents import (
    BiasedOpponent,
    CycleOpponent,
    RandomOpponent,
    SwitchingOpponent,
    WSLSOpponent,
)

AgentFactory = Callable[[int], object]
OpponentFactory = Callable[[int, int], object]

DEFAULT_AGENT_FACTORIES: list[tuple[str, AgentFactory]] = [
    ("Random baseline", lambda seed: RandomAgent(seed)),
    ("Frequency model", lambda seed: FrequencyAgent(seed)),
    ("First-order Markov model", lambda seed: MarkovAgent(seed)),
    ("Decayed Markov model (γ=0.90)", lambda seed: DecayMarkovAgent(seed, gamma=0.90)),
    ("Second-order Markov model", lambda seed: Markov2Agent(seed)),
]


def run_match(
    agent,
    opponent,
    rounds: int,
    seed: int,
    opponent_name: str,
    agent_name: str,
    rolling_window: int = 20,
) -> pd.DataFrame:
    """Run a match; the agent must choose before the opponent's current move is revealed.

    Includes round-by-round cumulative outcomes as well as rolling window performance
    to monitor transient dynamics and adaptation behavior.
    """
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    if rolling_window < 1:
        raise ValueError("rolling_window must be at least 1")

    history: list[Move] = []
    rows: list[dict[str, object]] = []
    wins = losses = draws = correct = predictions = 0
    recent_outcomes: list[str] = []

    for round_number in range(1, rounds + 1):
        agent_move, predicted = agent.choose(history)
        opponent_move = opponent.play(history)
        result = outcome(agent_move, opponent_move)
        if hasattr(opponent, "observe"):
            opponent.observe(agent_move, opponent_move)

        if predicted is not None:
            predictions += 1
            correct += int(predicted == opponent_move)

        wins += int(result == "win")
        losses += int(result == "loss")
        draws += int(result == "draw")

        recent_outcomes.append(result)
        if len(recent_outcomes) > rolling_window:
            recent_outcomes.pop(0)

        rolling_len = len(recent_outcomes)
        rolling_wins = recent_outcomes.count("win")
        rolling_losses = recent_outcomes.count("loss")
        rolling_win_rate = rolling_wins / rolling_len
        rolling_reward = (rolling_wins - rolling_losses) / rolling_len

        history.append(opponent_move)
        agent.observe(opponent_move)

        rows.append({
            "seed": seed,
            "opponent": opponent_name,
            "agent": agent_name,
            "round": round_number,
            "agent_move": agent_move,
            "opponent_move": opponent_move,
            "predicted_move": predicted,
            "outcome": result,
            "win_rate": wins / round_number,
            "prediction_accuracy": correct / predictions if predictions else float("nan"),
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "average_reward": (wins - losses) / round_number,
            "rolling_win_rate": rolling_win_rate,
            "rolling_reward": rolling_reward,
        })
    return pd.DataFrame(rows)


def run_experiments(
    rounds: int = 300,
    seeds: int = 5,
    switch_round: int = 150,
    rolling_window: int = 20,
    selected_agents: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compare agents across opponent types and independent seeds."""
    agent_factories = [
        (name, factory) for name, factory in DEFAULT_AGENT_FACTORIES
        if selected_agents is None or name in selected_agents
    ]
    opponent_factories = [
        ("Random", lambda seed: RandomOpponent(seed)),
        ("Biased (rock-heavy)", lambda seed: BiasedOpponent(seed)),
        ("Cyclic pattern", lambda seed: CycleOpponent()),
        ("Strategy switch", lambda seed: SwitchingOpponent(seed, switch_round)),
        ("Win-Stay, Lose-Shift", lambda seed: WSLSOpponent(seed)),
    ]
    frames = []
    for seed in range(seeds):
        for opponent_name, opponent_factory in opponent_factories:
            for agent_name, agent_factory in agent_factories:
                agent = agent_factory(seed * 100 + 11)
                opponent = opponent_factory(seed * 100 + 29)
                match_results = run_match(
                    agent,
                    opponent,
                    rounds,
                    seed,
                    opponent_name,
                    agent_name,
                    rolling_window=rolling_window,
                )
                match_results["rounds_per_match"] = rounds
                match_results["switch_round"] = switch_round
                match_results["agent_rng_seed"] = seed * 100 + 11
                match_results["opponent_rng_seed"] = seed * 100 + 29
                frames.append(match_results)
    return pd.concat(frames, ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize final per-match performance across seeds.

    Computes mean performance along with standard deviations and 95% confidence
    intervals across independent seeds to capture variability.
    """
    final_rows = results.sort_values("round").groupby(["seed", "opponent", "agent"], as_index=False).tail(1)

    grouped = final_rows.groupby(["opponent", "agent"], as_index=False)
    summary = grouped.agg(
        mean_win_rate=("win_rate", "mean"),
        std_win_rate=("win_rate", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        mean_reward=("average_reward", "mean"),
        std_reward=("average_reward", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        mean_prediction_accuracy=("prediction_accuracy", "mean"),
        std_prediction_accuracy=("prediction_accuracy", lambda s: float(s.std(ddof=1)) if len(s.dropna()) > 1 else 0.0),
        seeds=("seed", "nunique"),
    )

    # 95% Confidence Interval half-width: 1.96 * (std / sqrt(N))
    n = summary["seeds"].astype(float)
    summary["ci95_win_rate"] = np.where(
        n > 1,
        1.96 * (summary["std_win_rate"] / np.sqrt(n)),
        0.0,
    )
    summary["ci95_reward"] = np.where(
        n > 1,
        1.96 * (summary["std_reward"] / np.sqrt(n)),
        0.0,
    )
    summary["ci95_prediction_accuracy"] = np.where(
        (n > 1) & summary["mean_prediction_accuracy"].notna(),
        1.96 * (summary["std_prediction_accuracy"] / np.sqrt(n)),
        float("nan"),
    )
    return summary


def adaptation_latency(
    post_switch_wins: Sequence[bool],
    target_win_rate: float = 0.50,
    window: int = 20,
    sustain_rounds: int = 10,
) -> float:
    """Rounds after a strategy switch until the win rate has recovered.

    ``post_switch_wins`` holds one win flag per round played *after* the switch, in
    order. The win rate is measured over the most recent ``window`` of those rounds,
    so a window never mixes in pre-switch outcomes. Recovery is the first point where
    that win rate is at least ``target_win_rate`` and stays there for
    ``sustain_rounds`` consecutive rounds, which filters out lucky streaks.

    Returns the number of post-switch rounds played when the sustained stretch begins
    (so the smallest possible value is ``window``), or NaN if the agent never recovers
    within the match.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    if sustain_rounds < 1:
        raise ValueError("sustain_rounds must be at least 1")

    wins = np.asarray(post_switch_wins, dtype=int)
    if len(wins) < window:
        return float("nan")

    cumulative = np.concatenate(([0], np.cumsum(wins)))
    # window_rates[i] is the win rate over post-switch rounds (i + 1) .. (i + window).
    window_rates = (cumulative[window:] - cumulative[:-window]) / window

    streak = 0
    for index, rate in enumerate(window_rates):
        streak = streak + 1 if rate >= target_win_rate else 0
        if streak >= sustain_rounds:
            return float(index - sustain_rounds + 1 + window)
    return float("nan")


def evaluate_adaptation(
    results: pd.DataFrame,
    switch_round: int = 150,
    target_win_rate: float = 0.50,
    window: int = 20,
    sustain_rounds: int = 10,
) -> pd.DataFrame:
    """Evaluate agent adaptation behavior before and after strategy switch.

    Calculates:
      - pre_switch_win_rate: win rate up to switch_round
      - post_switch_win_rate: win rate strictly after switch_round
      - pre_switch_accuracy / post_switch_accuracy: prediction accuracy in each regime
      - pre_switch_reward / post_switch_reward: average reward in each regime
      - adaptation_latency: number of rounds after the switch until the win rate over
        the last ``window`` post-switch rounds reaches ``target_win_rate`` and holds it
        for ``sustain_rounds`` consecutive rounds (see ``adaptation_latency``). If the
        agent never recovers, adaptation_latency is float('nan').
    """
    if "opponent" in results.columns and "Strategy switch" in results["opponent"].values:
        eval_data = results[results["opponent"] == "Strategy switch"]
    else:
        eval_data = results

    records: list[dict[str, object]] = []
    groups = eval_data.groupby(["agent", "seed"])

    for (agent_name, seed), group in groups:
        sorted_group = group.sort_values("round")
        pre_group = sorted_group[sorted_group["round"] <= switch_round]
        post_group = sorted_group[sorted_group["round"] > switch_round]

        pre_rounds = len(pre_group)
        post_rounds = len(post_group)

        pre_win_rate = pre_group["outcome"].eq("win").sum() / pre_rounds if pre_rounds > 0 else float("nan")
        post_win_rate = post_group["outcome"].eq("win").sum() / post_rounds if post_rounds > 0 else float("nan")

        pre_reward = (
            (pre_group["outcome"].eq("win").sum() - pre_group["outcome"].eq("loss").sum()) / pre_rounds
            if pre_rounds > 0 else float("nan")
        )
        post_reward = (
            (post_group["outcome"].eq("win").sum() - post_group["outcome"].eq("loss").sum()) / post_rounds
            if post_rounds > 0 else float("nan")
        )

        def phase_accuracy(phase: pd.DataFrame) -> float:
            if not {"predicted_move", "opponent_move"}.issubset(phase.columns):
                return float("nan")
            predictions = phase[phase["predicted_move"].notna()]
            if predictions.empty:
                return float("nan")
            return float(predictions["predicted_move"].eq(predictions["opponent_move"]).mean())

        pre_accuracy = phase_accuracy(pre_group)
        post_accuracy = phase_accuracy(post_group)

        # Adaptation latency is measured on post-switch outcomes only. The match-level
        # rolling_win_rate column is not used here: just after the switch its window is
        # still full of pre-switch rounds, which would report an instant "recovery".
        latency = adaptation_latency(
            post_group["outcome"].eq("win").to_numpy(),
            target_win_rate=target_win_rate,
            window=window,
            sustain_rounds=sustain_rounds,
        )

        records.append({
            "agent": agent_name,
            "seed": seed,
            "pre_switch_win_rate": pre_win_rate,
            "post_switch_win_rate": post_win_rate,
            "win_rate_drop": pre_win_rate - post_win_rate if not math.isnan(pre_win_rate) and not math.isnan(post_win_rate) else float("nan"),
            "pre_switch_reward": pre_reward,
            "post_switch_reward": post_reward,
            "pre_switch_accuracy": pre_accuracy,
            "post_switch_accuracy": post_accuracy,
            "adaptation_latency": latency,
        })

    return pd.DataFrame(records)


def summarize_adaptation(adaptation_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize adaptation metrics by agent across seeds."""
    if adaptation_df.empty:
        return pd.DataFrame()

    def calc_mean_latency(s: pd.Series) -> float:
        valid = s.dropna()
        return float(valid.mean()) if not valid.empty else float("nan")

    def calc_success_rate(s: pd.Series) -> float:
        total = len(s)
        return float(s.notna().sum() / total) if total > 0 else 0.0

    summary = adaptation_df.groupby("agent", as_index=False).agg(
        mean_pre_win_rate=("pre_switch_win_rate", "mean"),
        mean_post_win_rate=("post_switch_win_rate", "mean"),
        mean_win_rate_drop=("win_rate_drop", "mean"),
        mean_pre_reward=("pre_switch_reward", "mean"),
        mean_post_reward=("post_switch_reward", "mean"),
        mean_latency=("adaptation_latency", calc_mean_latency),
        adaptation_success_rate=("adaptation_latency", calc_success_rate),
        seeds=("seed", "nunique"),
    )
    return summary


def validate_experiment_fairness(results: pd.DataFrame) -> dict[str, object]:
    """Validate that experimental runs adhere to fairness standards:
    equal rounds, identical seed schedules across all pairings, and schema consistency.
    """
    required_cols = {"seed", "opponent", "agent", "round", "agent_move", "opponent_move", "outcome", "win_rate"}
    missing = required_cols - set(results.columns)
    if missing:
        return {"valid": False, "errors": [f"Missing required columns: {missing}"]}

    errors: list[str] = []
    # Check rounds per match
    rounds_per_match = results.groupby(["seed", "opponent", "agent"])["round"].count()
    unique_round_counts = rounds_per_match.unique()
    if len(unique_round_counts) > 1:
        errors.append(f"Unequal round counts detected across matches: {unique_round_counts.tolist()}")

    # Check seed schedules
    seeds_per_pairing = results.groupby(["opponent", "agent"])["seed"].nunique()
    if len(seeds_per_pairing.unique()) > 1:
        errors.append(f"Unequal seed counts detected across opponent-agent pairings: {seeds_per_pairing.to_dict()}")

    return {
        "valid": len(errors) == 0,
        "total_matches": len(rounds_per_match),
        "rounds_per_match": int(unique_round_counts[0]) if len(unique_round_counts) == 1 else None,
        "seeds_count": int(seeds_per_pairing.iloc[0]) if not seeds_per_pairing.empty else 0,
        "errors": errors,
    }


def export_results(
    results: pd.DataFrame,
    output_dir: str | Path,
    prefix: str = "rps_experiment",
) -> dict[str, Path]:
    """Export raw round results and summary tables to CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results_file = out / f"{prefix}_raw.csv"
    summary_file = out / f"{prefix}_summary.csv"

    results.to_csv(results_file, index=False)
    summary = summarize(results)
    summary.to_csv(summary_file, index=False)

    return {"raw_csv": results_file, "summary_csv": summary_file}

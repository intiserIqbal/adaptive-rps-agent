"""Simulation and metrics for comparing agents against controlled opponents."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_rps.game import Move, outcome
from adaptive_rps.models import (
    Agent,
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

AgentFactory = Callable[[int], Agent]
OpponentFactory = Callable[[int, int], object]

DEFAULT_AGENT_FACTORIES: list[tuple[str, AgentFactory]] = [
    ("Random baseline", lambda seed: RandomAgent(seed)),
    ("Frequency model", lambda seed: FrequencyAgent(seed)),
    ("First-order Markov model", lambda seed: MarkovAgent(seed)),
    ("Decayed Markov model (γ=0.90)", lambda seed: DecayMarkovAgent(seed, gamma=0.90)),
    ("Second-order Markov model", lambda seed: Markov2Agent(seed)),
]


def run_match(
    agent: Agent,
    opponent,
    rounds: int,
    seed: int,
    opponent_name: str,
    agent_name: str,
    rolling_window: int = 20,
) -> pd.DataFrame:
    """Run a match; the agent must choose before the opponent's current move is revealed.

    Follows the agent contract in ``adaptive_rps.models``: ``choose()`` then
    ``observe()`` once per round, so ``agent`` should be fresh for each match.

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


def _select_agent_factories(
    selected_agents: Sequence[str] | None,
) -> list[tuple[str, AgentFactory]]:
    """Return the default agent factories named in ``selected_agents`` (all if None)."""
    if selected_agents is None:
        return list(DEFAULT_AGENT_FACTORIES)
    if isinstance(selected_agents, str):
        raise TypeError(
            "selected_agents must be a list of agent names, not a single string; "
            f"use [{selected_agents!r}] to select one agent"
        )

    known = [name for name, _ in DEFAULT_AGENT_FACTORIES]
    requested = list(selected_agents)
    if not requested:
        raise ValueError(
            "selected_agents is empty; pass None to run every agent, or choose from: "
            + ", ".join(known)
        )
    unknown = [name for name in requested if name not in known]
    if unknown:
        raise ValueError(
            f"Unknown agent name(s): {', '.join(map(repr, unknown))}. "
            "Choose from: " + ", ".join(known)
        )
    return [(name, factory) for name, factory in DEFAULT_AGENT_FACTORIES if name in requested]


def run_experiments(
    rounds: int = 300,
    seeds: int = 5,
    switch_round: int = 150,
    rolling_window: int = 20,
    selected_agents: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compare agents across opponent types and independent seeds.

    ``switch_round`` is the last round the strategy-switch opponent plays its first
    strategy, so it must leave at least one round on each side of the switch:
    ``1 <= switch_round < rounds``. ``selected_agents`` takes names from
    ``DEFAULT_AGENT_FACTORIES``; ``None`` runs all of them.

    Raises ValueError (or TypeError for a bare string of agent names) on invalid
    settings, before any match is played.
    """
    if rounds < 1:
        raise ValueError(f"rounds must be at least 1 (got {rounds})")
    if seeds < 1:
        raise ValueError(f"seeds must be at least 1 (got {seeds})")
    if rolling_window < 1:
        raise ValueError(f"rolling_window must be at least 1 (got {rolling_window})")
    if not 1 <= switch_round < rounds:
        raise ValueError(
            f"switch_round must be between 1 and rounds - 1 ({rounds - 1}) so that the "
            f"strategy-switch opponent plays both strategies (got {switch_round})"
        )
    agent_factories = _select_agent_factories(selected_agents)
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


def match_opponent_moves(
    results: pd.DataFrame,
    agent_name: str,
    opponent_name: str,
    seed: int,
) -> list[Move]:
    """Return the opponent's moves, in round order, from one benchmark match.

    A match is identified by agent, opponent *and* seed. Replaying these moves into a
    fresh agent through ``observe()`` reproduces what that agent learned in the match.
    Concatenating several seeds' moves instead would create transitions (the last move
    of one match followed by the first of the next) that never happened in any match.

    Raises ValueError if no such match exists or the rows do not form one match.
    """
    match = results[
        (results["agent"] == agent_name)
        & (results["opponent"] == opponent_name)
        & (results["seed"] == seed)
    ].sort_values("round")
    if match.empty:
        raise ValueError(
            f"No benchmark match for agent {agent_name!r}, opponent {opponent_name!r}, seed {seed}"
        )
    expected_rounds = list(range(1, len(match) + 1))
    if match["round"].tolist() != expected_rounds:
        raise ValueError(
            f"Rows for agent {agent_name!r}, opponent {opponent_name!r}, seed {seed} "
            "do not form a single match (rounds are missing or repeated)"
        )
    return match["opponent_move"].tolist()


# Two-sided 95% critical values of Student's t distribution, t_{0.975, df}, for
# df = 1..30. Kept as a table so the package does not need SciPy.
_T_CRITICAL_95 = (
    12.706205, 4.302653, 3.182446, 2.776445, 2.570582,
    2.446912, 2.364624, 2.306004, 2.262157, 2.228139,
    2.200985, 2.178813, 2.160369, 2.144787, 2.131450,
    2.119905, 2.109816, 2.100922, 2.093024, 2.085963,
    2.079614, 2.073873, 2.068658, 2.063899, 2.059539,
    2.055529, 2.051831, 2.048407, 2.045230, 2.042272,
)
_Z_975 = 1.959964


def t_critical_95(df: int) -> float:
    """Two-sided 95% critical value of Student's t distribution with ``df`` degrees of freedom.

    Exact (to six decimals) for df <= 30; above that, a series expansion around the
    normal quantile that stays within 1e-4 of the exact value.
    """
    if df < 1:
        raise ValueError(f"df must be at least 1 (got {df})")
    if df <= len(_T_CRITICAL_95):
        return _T_CRITICAL_95[df - 1]
    z = _Z_975
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
    )


def _sample_std(values: pd.Series) -> float:
    """Sample standard deviation across seeds; NaN when fewer than two values exist."""
    valid = values.dropna()
    return float(valid.std(ddof=1)) if len(valid) > 1 else float("nan")


def _ci95_half_width(values: pd.Series) -> float:
    """Half-width of a t-based 95% confidence interval for the mean across seeds.

    NaN when fewer than two values exist: with one seed, variability between seeds
    cannot be measured, so no interval is reported rather than a misleading zero.
    """
    valid = values.dropna()
    n = len(valid)
    if n < 2:
        return float("nan")
    return t_critical_95(n - 1) * float(valid.std(ddof=1)) / math.sqrt(n)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize final per-match performance across seeds.

    For each opponent/agent pairing, reports the mean of the final-round metrics
    across independent seeds, their sample standard deviation, and the half-width of
    a 95% confidence interval for the mean, ``t_{0.975, S-1} * s / sqrt(S)``. The
    t critical value replaces the normal 1.96, which understates the interval for
    the small seed counts used here (for S = 5 it is 2.78).

    The std and ci95 columns are NaN, meaning "not measurable", when fewer than two
    seeds contribute a value: a single seed gives no information about variability.
    """
    final_rows = results.sort_values("round").groupby(["seed", "opponent", "agent"], as_index=False).tail(1)

    grouped = final_rows.groupby(["opponent", "agent"], as_index=False)
    return grouped.agg(
        mean_win_rate=("win_rate", "mean"),
        std_win_rate=("win_rate", _sample_std),
        mean_reward=("average_reward", "mean"),
        std_reward=("average_reward", _sample_std),
        mean_prediction_accuracy=("prediction_accuracy", "mean"),
        std_prediction_accuracy=("prediction_accuracy", _sample_std),
        seeds=("seed", "nunique"),
        ci95_win_rate=("win_rate", _ci95_half_width),
        ci95_reward=("average_reward", _ci95_half_width),
        ci95_prediction_accuracy=("prediction_accuracy", _ci95_half_width),
    )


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

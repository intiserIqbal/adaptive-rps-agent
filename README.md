# Adaptive RPS Agent

A small, reproducible research demo that compares online opponent models in Rock-Paper-Scissors (RPS). Play against the models, run controlled experiments, and inspect how predictions and outcomes change when an opponent changes strategy.

**Research question:** How do frequency-based and first-order Markov models compare when predicting and exploiting stationary and changing opponent behavior?

## Why use this project?

- See how simple, interpretable models learn from an opponent's move history.
- Compare agents against controlled opponents using consistent rounds and seed schedules.
- Explore win rate, prediction accuracy, reward, and adaptation without treating them as interchangeable measures.
- Re-run experiments locally and download the round-level results for further analysis.

This is an educational experiment, not a claim that the agents can predict arbitrary people or beat a truly random opponent.

## Features

- **Agents:** random baseline, frequency model, first-order Markov, decayed Markov, and second-order Markov.
- **Opponents:** uniform random, rock-biased, cyclic, strategy-switching, and Win-Stay, Lose-Shift.
- **Live Arena:** play against an agent and see its evolving move beliefs.
- **Benchmarks:** compare models across opponents and independent seeds, with learning curves and confidence bands.
- **Adaptation analysis:** inspect post-switch recovery, adaptation latency, and prediction accuracy by phase.
- **Model Brain and Theory:** explore learned transitions and read plain-language explanations.
- **Exports:** download round-level data with predictions, outcomes, seed values, and run settings, plus a separate adaptation summary.

The Home page includes a short introduction video from [`assets/adaptive-rps-intro.mp4`](assets/adaptive-rps-intro.mp4).

## Quick start

Requires Python 3.11 or newer.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python -m streamlit run app.py
```

If PowerShell blocks environment activation, use the venv interpreter directly or activate from Command Prompt with `.venv\Scripts\activate.bat`. Do not weaken the system-wide execution policy just for this project.

### macOS or Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python -m streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`) when the dashboard starts.

## Using the dashboard

1. Select **Live Arena** to play a few rounds and observe the agent's belief about your next move.
2. Select **Benchmarks** and choose the round count, seed count, switch round, and agent models in the sidebar.
3. Click **Run benchmark**. Changing settings alone does not rerun an experiment.
4. Choose an opponent to inspect its learning curves. For **Strategy switch**, review the adaptation summary and download it separately from the round-level CSV.
5. Open **Model Brain** to inspect actual Live Arena or benchmark data. Open **Theory** for explanations of the models and experiment.

## Experiment and metrics

An agent chooses its move before the current opponent move is revealed. It observes that move only after the round, avoiding current-round data leakage. Each agent/opponent pairing uses the same round count and experiment seed schedule.

- **Win rate:** fraction of rounds won.
- **Average reward:** wins are `+1`, draws `0`, and losses `-1`.
- **Prediction accuracy:** measured only when an agent made an explicit prediction; it is undefined for the random baseline.
- **Adaptation latency:** post-switch rounds until the rolling win-rate threshold is reached and sustained. The documented defaults use a 20-round window and 10-round sustain period.

The exported round-level CSV includes each prediction, experiment seed, agent and opponent RNG seeds, rounds per match, and strategy switch round. For metric definitions and reproducibility details, see [the experiment protocol](docs/experiment-protocol.md).

### Run an experiment from Python

```python
from adaptive_rps.experiment import (
    evaluate_adaptation,
    export_results,
    run_experiments,
    summarize,
)

results = run_experiments(rounds=300, seeds=5, switch_round=150)
print(summarize(results))
print(evaluate_adaptation(results, switch_round=150))
export_results(results, output_dir="results", prefix="run_300r_5s")
```

## Project layout

```text
app.py                       Streamlit dashboard
src/adaptive_rps/game.py     RPS rules and outcomes
src/adaptive_rps/models.py   Learning agents
src/adaptive_rps/opponents.py Controlled opponents
src/adaptive_rps/experiment.py Simulation, metrics, and CSV export
tests/                       Unit, experiment, and dashboard-flow tests
docs/                        Project brief and experiment protocol
assets/                      Move artwork and introduction video
```

## Tests and checks

```powershell
python -m pytest
ruff check .
```

GitHub Actions runs the test suite and Ruff on pushes and pull requests.

## Limitations

These are simple educational baselines. Their performance depends on the opponent's behavior and random variation. A genuinely uniform random opponent has no exploitable pattern in expectation. Use multiple seeds, report variability, and avoid claims of universal performance or generalization to arbitrary human players.

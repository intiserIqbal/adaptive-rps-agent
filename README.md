# Adaptive RPS Agent

[![CI](https://github.com/intiserIqbal/adaptive-rps-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/intiserIqbal/adaptive-rps-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<p align="center">
  <img src="assets/intro.gif" width="80%" alt="Adaptive RPS Agent introduction">
</p>

**Adaptive RPS Agent** is an educational research project comparing online opponent models in Rock-Paper-Scissors (RPS). Play against the models, run controlled experiments, and inspect how predictions and outcomes change when an opponent changes strategy.

The project asks: **How do frequency-based and first-order Markov models compare when predicting and exploiting stationary and changing opponent behavior?**

## Table of Contents

- [Project Features](#project-features)
- [Getting Started](#getting-started)
- [Using the Dashboard](#using-the-dashboard)
- [Agents and Opponents](#agents-and-opponents)
- [Experiment Design and Metrics](#experiment-design-and-metrics)
- [Running Experiments from Python](#running-experiments-from-python)
- [Project Structure](#project-structure)
- [Tests and CI](#tests-and-ci)
- [Limitations](#limitations)
- [License](#license)

## Project Features

- **Live Arena** — play against an AI model and inspect its evolving belief about your next move.
- **Benchmarks** — compare agents across controlled opponents and independent seeds, with interactive learning curves and confidence bands.
- **Adaptation analysis** — examine post-switch recovery, adaptation latency, and prediction accuracy by phase.
- **Model Brain** — inspect learned move-transition probabilities from real Live Arena or benchmark data.
- **Theory** — review plain-language explanations of the models and experimental assumptions.
- **CSV exports** — download round-level results with predictions, outcomes, seed values, and run settings, plus a separate adaptation summary.

## Getting Started

Requires Python 3.11 or newer.

### Windows PowerShell

```powershell
git clone https://github.com/intiserIqbal/adaptive-rps-agent.git
cd adaptive-rps-agent
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python -m streamlit run app.py
```

### macOS or Linux

```bash
git clone https://github.com/intiserIqbal/adaptive-rps-agent.git
cd adaptive-rps-agent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python -m streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`, when the application starts. If PowerShell blocks activation, use the venv interpreter directly or activate from Command Prompt with `.venv\Scripts\activate.bat`; do not weaken the system-wide execution policy for this project.

## Using the Dashboard

### Live Arena

Choose an agent and click a hand to play a move. The dashboard shows the round result, recent history, and the model's current belief about your next move. Reset the match to start a fresh history.

### Benchmarks

Set the rounds per match, independent seed count, strategy switch round, and agent models in the sidebar. Select **Run benchmark** to run the experiment; changing settings alone does not rerun it. Choose an opponent to inspect its learning curves. For the strategy-switch opponent, review and download the adaptation summary.

The round-level CSV records each prediction, experiment seed, agent and opponent RNG seeds, rounds per match, and strategy switch round. The adaptation summary is provided as a separate CSV.

### Model Brain and Theory

Model Brain visualizes patterns learned from a played match or completed benchmark. With no match data, it explains how to generate some. Theory describes the models, opponent behaviors, and interpretation of the results.

## Agents and Opponents

| Agent | Approach |
|---|---|
| Random baseline | Selects moves uniformly; it does not make explicit predictions. |
| Frequency model | Counters the most frequently observed opponent move. |
| First-order Markov | Predicts the next move based on the opponent's previous move. |
| Decayed Markov | Uses exponentially decayed transition counts to respond to changing behavior. |
| Second-order Markov | Conditions predictions on the previous two opponent moves, with lower-order fallbacks. |

| Controlled opponent | Behavior |
|---|---|
| Random | Uniform independent moves. |
| Biased (rock-heavy) | Fixed distribution favoring Rock. |
| Cyclic pattern | Repeats Rock, Paper, Scissors. |
| Strategy switch | Changes its move distribution partway through the match. |
| Win-Stay, Lose-Shift | Repeats after a win or draw and switches after a loss. |

## Experiment Design and Metrics

An agent chooses its move before the current opponent move is revealed. It observes that move only after the round, preventing current-round data leakage. Comparisons use consistent round counts and seed schedules.

- **Win rate** is the fraction of rounds won.
- **Average reward** assigns `+1` to a win, `0` to a draw, and `-1` to a loss.
- **Prediction accuracy** is calculated only for rounds with an explicit prediction. It is undefined for the random baseline.
- **Adaptation latency** is the post-switch time until a rolling win-rate threshold is reached and sustained. The documented defaults use a 20-round window and 10-round sustain period.
- **Confidence intervals** and standard deviations summarize variation across independent seeds.

Prediction accuracy and win rate measure different things. A correct prediction is not automatically a win unless the agent chooses the counter-move.

See [the experiment protocol](docs/experiment-protocol.md) for hypotheses, metric definitions, adaptation details, and reproducibility notes.

## Running Experiments from Python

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

## Project Structure

```text
app.py                       Streamlit dashboard
src/adaptive_rps/game.py     RPS rules and outcomes
src/adaptive_rps/models.py   Learning agents
src/adaptive_rps/opponents.py Controlled opponents
src/adaptive_rps/experiment.py Simulation, metrics, and CSV export
tests/                       Unit, experiment, and dashboard-flow tests
docs/                        Project brief and experiment protocol
assets/                      Move artwork and introduction GIF
```

## Tests and CI

Run the local checks from the repository root:

```powershell
python -m pytest
ruff check .
```

GitHub Actions runs tests and Ruff on pushes and pull requests.

## Limitations

These are simple, interpretable educational baselines, not state-of-the-art AI. Performance depends on opponent behavior and random variation. A genuinely uniform random opponent has no exploitable pattern in expectation. Use multiple seeds, report variability, and avoid claims of universal performance or generalization to arbitrary human players.

## License

Distributed under the [MIT License](LICENSE).

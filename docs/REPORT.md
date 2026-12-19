# REPORT

**Project:** Adaptive Rock–Paper–Scissors Agent  
**Repository:** `intiserIqbal/adaptive-rps-agent`  
**Report date:** December 20, 2026  
**Team members (Git author names):** Intiser Iqbal, Aryan Sami, MdRakibul726

*Scope: non-merge commits on `main` dated October 5–December 16, 2026. Weeks below are Monday–Sunday calendar weeks with activity; inactive intervals are omitted. Contributions are attributed only where the commit author and changed files support them.*

## Weekly Updates

### Week 1 (October 5 – October 11)

**Intiser Iqbal** opened the repository with the initial project documentation and MIT license (`README.md`, `LICENSE`; commit `b049bda`). This established the project identity and initial public-facing description. The commit does not yet show application or experiment code, so this period represents repository setup rather than a completed prototype.

### Week 2 (October 12 – October 18)

**Intiser Iqbal** added the initial working experiment framework (`5028d7e`). The commit introduced the Streamlit entry point, package/build configuration, GitHub Actions CI, and core modules for RPS rules, agents, opponents, and experiments (`app.py`, `src/adaptive_rps/`, `tests/`, `pyproject.toml`, `requirements.txt`, `.github/workflows/ci.yml`). This is the main architectural foundation: game logic, model behavior, controlled opponents, experiment orchestration, presentation, and tests are represented as separate concerns. A later commit in this week records a GPG-signing check; it is repository workflow evidence, not an application feature.

### Week 3 (October 19 – October 25)

**MdRakibul726** expanded experimental evaluation (`5483a4f`). Changes to `src/adaptive_rps/experiment.py` and `tests/test_experiment.py` added adaptation metrics and seed-variability analysis; `docs/experiment-protocol.md` documented the experimental procedure. This moved the project from a basic simulator toward reproducible comparison, with results and metric definitions treated as explicit project outputs.

### Week 4 (November 9 – November 15)

**Aryan Sami** extended the model set and interactive experience (`c907002`). The commit added decayed and second-order Markov models, the Streamlit Live Arena, associated experiment integration and tests, and a change audit (`src/adaptive_rps/models.py`, `app.py`, `src/adaptive_rps/experiment.py`, `tests/`, `README.md`, `others/AUDIT_OF_CHANGES.md`). These additions broadened the baseline system to address concept drift and longer move sequences.  
**MdRakibul726** refined adaptation evaluation (`e6dae71`), changing the experiment implementation, protocol, and tests so latency is measured using post-switch outcomes rather than a window contaminated by pre-switch rounds. This was an important correctness improvement to the interpretation of recovery.

### Week 5 (November 23 – November 29)

**Aryan Sami** added a Win-Stay, Lose-Shift opponent to the benchmark and polished its dashboard presentation (`7a1a360`). The change touched opponent and experiment modules, tests, README, and the change audit. The benchmark now includes an outcome-driven opponent in addition to distributional, cyclic, and switching scenarios. The dashboard work made the growing experiment set easier to explore.

### Week 6 (November 30 – December 6)

**Intiser Iqbal** focused on onboarding and interface presentation (`62444be`, `bbceffc`). The commits refreshed the Streamlit dashboard, added its theme and move artwork, improved setup and usage guidance, and reorganized the README around a centered introduction GIF, project features, installation, and usage. They also added the project brief and expanded dashboard and experiment tests. The second commit replaced the intro video asset with `assets/intro.gif` and updated the application and test coverage accordingly.

### Week 7 (December 14 – December 20)

**MdRakibul726** corrected benchmark inspection and statistical reporting (`7ff8cd2`). Model Brain now replays one benchmark seed at a time instead of inventing transitions by joining separate matches. Experiment summaries use seed-based variability and a Student’s *t* interval, with variability shown as unavailable when a single seed cannot estimate it. Tests and protocol documentation were updated; the agent interface documentation was also clarified. A follow-up documentation commit (`212248c`) aligned the results-table caption with the UI and enumerated the available agents and opponents.  
**Intiser Iqbal** removed the duplicated homepage introduction and adjusted its UI test (`c1f3a42`), leaving one introduction before the navigation options.

## Summary and Current Status

- **Completion:** The main branch contains a playable Streamlit demonstration and a reproducible experiment framework for comparing multiple online agents against five controlled opponent types.
- **Milestones:** Modular game/model/experiment code; Live Arena and benchmark dashboard; post-switch adaptation analysis; CSV result export; documented methodology; automated tests and CI; seed-isolated Model Brain inspection.
- **Evidence boundary:** Commit history confirms implementation and tests were added, but does not by itself establish measured research conclusions, teammate review, or course submission completion.
- **Immediate next steps:** Run the current main-branch checks, rehearse the demo using precomputed benchmark results, and have each contributor validate the explanation of their own committed work. Keep conclusions tied to the measured seeds and opponent scenarios.

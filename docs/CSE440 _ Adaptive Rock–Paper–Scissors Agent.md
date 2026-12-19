**CSE 440.01 — PROJECT BRIEF**

# **Adaptive Rock–Paper–Scissors Agent**

*Project overview, research plan, and AI-assisted software engineering standards*

GitHub: [intiserIqbal/adaptive-rps-agent: This repo contains project information about our required course project that me and my teammates decided to work on related to our course, CSE440, Artificial Intelligence offered by North South University.](https://github.com/intiserIqbal/adaptive-rps-agent)

# **Purpose of this document**

This document gives the team a shared definition of the project, the research question, the system boundaries, and the engineering practices we will follow while using AI coding assistants. It is intended to be copied into Google Docs and maintained as a living project brief. Any proposed change to scope, metrics, or architecture should be discussed by the team and reflected here before implementation.

# **1\. Project at a glance**

Adaptive Rock–Paper–Scissors AI is a small, reproducible experiment and interactive demonstration. It compares simple opponent-modeling strategies to investigate whether using an opponent’s recent history can help an agent predict and exploit non-random behavior, and how quickly it responds when an opponent changes strategy.

* Project type: educational AI experiment with a playable interface and a results dashboard.  
* Primary implementation: Python, pytest, NumPy, pandas, Matplotlib, and Streamlit.  
* Core comparison: a random baseline, a frequency-based opponent model, and a first-order Markov opponent model.  
* Evaluation setting: controlled opponents, including random, biased/rock-heavy, cyclic, and strategy-switching behavior.  
* Reproducibility: fixed seeds, documented configurations, consistent evaluation procedures, tests, and version-controlled changes.  
* Out of scope for the current version: webcam/computer vision, deep learning, user accounts, databases, complex frontend frameworks, and unrelated features.

# **2\. Research question and objectives**

**Research question:** How do frequency-based and first-order Markov opponent models compare in predicting and exploiting patterns in Rock–Paper–Scissors under stationary and changing opponent strategies?

## **Objectives**

* Implement a random baseline and two interpretable opponent-modeling approaches.  
* Evaluate the agents against controlled opponents under consistent conditions.  
* Measure prediction accuracy separately from game outcomes and reward.  
* Study adaptation after a strategy-switching opponent changes behavior.  
* Present results in a small dashboard and explain what the results do—and do not—show.

# **3\. Users and main workflow**

The intended users are the project team, course instructor, and classmates reviewing the demonstration. The interface should make it possible to understand the agents, play a short game, run or inspect controlled experiments, and interpret the resulting metrics without needing to read the source code first.

1. Select or play a Rock–Paper–Scissors game against an available agent.  
2. Choose a supported opponent scenario or experiment configuration.  
3. Run reproducible evaluations using recorded seeds and settings.  
4. Inspect charts or tables for win rate, prediction accuracy where defined, average reward, and adaptation after a switch.  
5. Read concise explanations of each agent, the experiment setup, and the limitations.

# **4\. Functional requirements**

* **FR-1 — Game rules:** Implement valid Rock–Paper–Scissors moves and correct win/loss/draw outcomes.  
* **FR-2 — Agents:** Provide random, frequency-based, and first-order Markov agents behind a clear, consistent interface.  
* **FR-3 — Opponent scenarios:** Support controlled random, biased/rock-heavy, cyclic, and strategy-switching opponents.  
* **FR-4 — Fair evaluation:** Evaluate agents under comparable round counts, opponent conditions, seed schedules, and scoring rules.  
* **FR-5 — Metrics:** Calculate and label win rate, prediction accuracy when meaningful, average reward, and relevant adaptation behavior.  
* **FR-6 — Results:** Save experiment outputs in a documented, machine-readable format and summarize them for comparison.  
* **FR-7 — Dashboard:** Display relevant results and handle undefined or missing metrics without crashing or misleading the user.  
* **FR-8 — Documentation:** Explain setup, execution, agent behavior, experimental methodology, metrics, and known limitations.

# **5\. Non-functional requirements and quality attributes**

* **Correctness:** Game outcomes, predictions, metric definitions, and aggregations must match their documented meaning.  
* **Reproducibility:** The same code, configuration, and random seeds should reproduce the same deterministic experiment behavior where the libraries and execution environment permit it.  
* **Maintainability:** Keep game rules, agent logic, experiment orchestration, metric calculations, and presentation code separated.  
* **Testability:** Core behavior must be testable without launching the Streamlit interface.  
* **Usability:** The dashboard should use clear labels, explain metrics, and avoid implying that prediction accuracy and win rate are interchangeable.  
* **Performance:** The project should run comfortably on a typical student laptop for its intended demonstration-scale experiments; avoid premature optimization.  
* **Reliability:** Invalid configurations and missing values should produce clear errors or safe handling rather than silent, misleading results.  
* **Security and privacy:** The current scope has no accounts or sensitive user data. Do not add data collection, credentials, network services, or access-control systems without a justified requirement.

# **6\. System architecture and boundaries**

Use a small modular architecture rather than a large all-in-one script. Keep modules focused and define their inputs and outputs explicitly. The exact filenames may evolve, but the responsibilities should remain distinct.

* **Game/rules layer:** Valid moves, outcome calculation, and reward mapping.  
* **Agent layer:** A shared agent interface plus random, frequency-based, and first-order Markov implementations.  
* **Opponent layer:** Controlled opponent strategies, including the strategy-switching scenario.  
* **Experiment layer:** Seed management, round loops, configuration, logging, and result collection.  
* **Metrics layer:** Metric calculations and aggregation, including explicit handling of undefined prediction accuracy.  
* **Presentation layer:** Streamlit user interface, charts, tables, and explanations.  
* **Quality layer:** pytest tests, linting, CI checks, documentation, and release/demo instructions.

## **Design principles to apply**

* Separation of concerns: each module should have a clear responsibility.  
* Single responsibility: each function or class should do one coherent job.  
* KISS: prefer the simplest design that meets the documented requirements.  
* YAGNI: do not add speculative features or infrastructure that the current experiment does not need.  
* Open for extension: new agents or opponent scenarios should fit existing interfaces without rewriting unrelated modules.  
* Idempotent experiment runs: running a documented configuration again should not silently mix old results with new results. Use explicit output paths or run identifiers and document overwrite behavior.  
* Reproducible randomness: use explicit seeds and avoid hidden, uncontrolled sources of randomness in experiments.

# **7\. Experimental validity rules**

The project’s main claim must come from controlled comparisons, not from a single favorable run or a visually appealing chart.

* Use the same opponent conditions, round counts, scoring rules, and seed schedule when comparing agents.  
* Make the prediction timing explicit: an agent must not use the current opponent move to predict that same move.  
* Document when an agent observes the opponent move and updates its model.  
* Report prediction accuracy separately from win rate. A correct prediction does not automatically mean a win unless the agent selects the counter-move correctly.  
* Treat prediction accuracy as undefined—not zero—when an agent does not produce predictions, such as a purely random baseline, unless a separate, justified baseline definition is adopted.  
* Use multiple seeds and report variation where practical; do not present one run as definitive evidence.  
* For strategy-switching opponents, define the switch point and report how adaptation is measured after the change.  
* Record the configuration, seeds, code version, dependency environment, and metric definitions used for each reported result.  
* Do not claim statistical significance or general superiority unless the analysis supports that claim.

# **8\. AI-assisted software engineering workflow**

AI tools may accelerate implementation, test generation, explanation, and refactoring. They do not replace team ownership. A human team member remains responsible for every accepted change and must be able to explain and defend it.

6. **Define before prompting:** Provide the AI with the relevant requirement, module responsibility, existing interfaces, constraints, and acceptance tests. Ask it to stay within scope.  
7. **Work in small changes:** Request one focused change at a time. Avoid generating or rewriting the entire project when a small patch is sufficient.  
8. **Review before accepting:** Inspect the diff, names, control flow, dependencies, edge cases, and consistency with the architecture. Reject unnecessary abstractions and unsupported claims.  
9. **Test behavior:** Write or review tests before or alongside implementation. Include normal cases, edge cases, invalid inputs, and regression cases.  
10. **Verify independently:** Run tests and linting locally and through CI where configured. Do not trust a claim that code works unless the relevant checks actually ran.  
11. **Document AI use:** Follow course rules for acknowledging AI assistance. Cite or disclose AI-generated material where required; verify all factual and research claims against reliable sources.  
12. **Keep changes traceable:** Use focused branches, meaningful commits, pull requests, and peer review. Do not commit generated results or large datasets by default unless they are intentionally part of the deliverable.

## **Example prompt for a coding assistant**

*“Inspect the existing agent interface and tests before editing. Implement only the first-order Markov prediction update required by FR-2. Do not change the UI, experiment schema, or unrelated files. Explain the approach and edge cases first, then propose a minimal patch. Add tests for unseen transitions, ties, insufficient history, and ensuring the prediction does not use the current opponent move. Run the relevant tests and report the exact commands and results. Do not claim success for checks you did not run.”*

# **9\. Testing, CI, and release gates**

A change is not ready to merge simply because it runs once on the author’s machine.

* Unit tests: game outcomes, reward mapping, agent decisions/updates, and metric calculations.  
* Integration tests: a complete experiment produces the expected schema and consistent counts.  
* Regression tests: previously fixed behavior remains correct.  
* Edge cases: empty history, unseen Markov transitions, ties, invalid moves/configurations, zero rounds, missing values, and undefined baseline metrics.  
* Static checks: run the project’s configured linter and formatting checks.  
* CI: automate tests and linting once the workflow is configured; require successful checks before merging when available.  
* Release check: install from documented dependencies in a clean environment, run tests, launch the dashboard, and verify the demo path.

## **Observability and results hygiene**

* Give each experiment a clear configuration and run identifier.  
* Record errors and key run settings clearly; avoid noisy logging that obscures useful information.  
* Validate output columns, row counts, and metric ranges before plotting.  
* Keep raw or large outputs out of Git unless the team has intentionally chosen to version them; commit small summaries or scripts that regenerate them instead.  
* Never hide failed runs or selectively report only favorable seeds.

# **10\. Git collaboration and team responsibilities**

Use a branch per focused task and open pull requests into the shared main branch. At least one teammate should review each meaningful change. The author should describe the purpose, tests run, and any limitations in the PR.

* Member 1 — Agent and game logic: validate agent behavior, interfaces, edge cases, and unit tests.  
* Member 2 — Experiments and evaluation: validate fairness, seeds, metrics, result aggregation, and interpretation.  
* Member 3 — Dashboard and integration: validate the UI, missing-value handling, setup instructions, CI, and demo readiness.  
* Shared responsibility: all members review at least one PR, understand the full research question and pipeline, and contribute to the final report and presentation.

## **Suggested pull request checklist**

* The change maps to a documented requirement or an agreed defect.  
* The diff is focused and contains no unrelated refactoring.  
* Tests cover the new behavior and relevant edge cases.  
* Tests and linting were run; actual results are stated.  
* No data leakage, misleading metric handling, or undocumented experiment changes were introduced.  
* Documentation is updated where behavior or workflow changed.  
* A teammate reviewed the change before merge.

# **11\. Definition of done**

* The feature satisfies its acceptance criteria and has a clear owner.  
* The implementation is readable, modular, and no more complex than necessary.  
* Relevant automated tests pass and lint checks pass, or any known failure is documented and explicitly accepted.  
* The experiment remains reproducible and the metrics retain their documented meanings.  
* The README and any relevant protocol documentation are up to date.  
* The change is reviewed and merged through the team’s agreed Git workflow.  
* The team can explain why the change is needed, how it works, and what evidence supports it.

# **12\. Known limitations and honest interpretation**

Rock–Paper–Scissors is a deliberately small testbed. Results against the selected controlled opponents do not establish that an agent can predict arbitrary human behavior or generalize to unrelated environments. Frequency and first-order Markov models are simple, interpretable baselines; their performance depends on the opponent patterns and experiment design. The final report should distinguish measured findings from hypotheses, describe limitations, and avoid claims broader than the evidence.

# **13\. Course deliverables and project documentation**

The course manual describes a project update deliverable and a final submission with presentation/report materials, code, and a one-minute demo video. Confirm the exact deadlines, file names, and repository organization against the current course manual and instructor announcements. Keep the public repository organized, the README runnable, the commit history meaningful, and AI/research sources acknowledged according to course rules.

## **Suggested documentation files**

* README.md — project summary, setup, run instructions, tests, and demo entry point.  
* docs/experiment-protocol.md — hypotheses, scenarios, seeds, metrics, prediction timing, and reproduction steps.  
* docs/architecture.md — module responsibilities and data flow.  
* docs/decisions.md — short records of important design choices and their rationale.  
* docs/ai-use.md — AI tools used and the team’s verification/acknowledgment practice, if useful or required.  
* tests/ — automated tests for rules, agents, metrics, and integration behavior.  
* support/ or course-required folder — approved reports, presentations, and demo artifacts, following the instructor’s required structure.

# **14\. Traditional SWE vs. AI-assisted SWE in this project**

| Dimension | Traditional emphasis | Our AI-assisted practice |
| :---- | :---- | :---- |
| **Main bottleneck** | Writing and debugging code | Clear requirements, experimental design, and review |
| **Primary risk** | Implementation mistakes | Plausible but incorrect logic, data leakage, overengineering, and unsupported claims |
| **Testing** | May happen after implementation | Tests and acceptance criteria guide generation and review |
| **Refactoring** | Can be postponed due to effort | Use AI to propose small refactors, but validate behavior with tests |
| **Responsibility** | Developer owns the code | Team still owns every AI-assisted change and its evidence |

# **15\. Team agreement**

We will treat AI-generated code as a proposal, not as verified truth. We will keep the scope small, preserve reproducibility, review changes, test behavior, document decisions, and make research claims only when supported by our results. A feature is complete when it is correct, understandable, tested, reproducible where relevant, and reviewable by another teammate.

**Project repository:** adaptive-rps-agent  
**Document owner:** Project team  
**Status:** Working brief — update as requirements and validated decisions evolve
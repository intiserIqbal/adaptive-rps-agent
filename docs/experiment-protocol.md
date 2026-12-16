# Experiment Protocol: Adaptive Rock-Paper-Scissors Agent

## 1. Overview and Research Questions

This experiment investigates online opponent modeling in Rock-Paper-Scissors (RPS), evaluating how well different learning agents predict and exploit stationary and non-stationary patterns.

### Core Research Questions
1. **Stationary Exploitation:** Can frequency-based or first-order Markov opponent models reliably outperform a uniform random baseline when faced with stationary non-uniform opponent policies (e.g., rock-biased or cyclic sequences)?
2. **Prediction Accuracy vs. Outcome:** Does a higher prediction accuracy consistently translate into a higher win rate and reward across distinct opponent dynamics?
3. **Adaptation Under Strategy Shifts:** When an opponent suddenly alters its strategy midway through an encounter, how rapidly and effectively do the respective models detect the shift and recover exploitative performance?

---

## 2. Formal Hypotheses

* **Hypothesis 1 (Stationary Bias):** Against a biased opponent with a stationary move distribution (e.g., 70% Rock), the **Frequency Model** will converge to counter the dominant move, yielding an expected win rate significantly exceeding 33.3% and approaching the theoretical optimum (70%).
* **Hypothesis 2 (Sequential/Cyclic Patterns):** Against a deterministic cyclic opponent ($R \to P \to S \to R$), the **First-Order Markov Model** will achieve near 100% prediction accuracy and win rate once the transition matrix is populated, whereas the Frequency Model will fail to outperform chance (~33.3%) because marginal move frequencies remain uniform.
* **Hypothesis 3 (Adaptation Latency):** In a non-stationary strategy-switch scenario (shifting from Rock-heavy to Scissors-heavy at round $K$), both learning models will experience an immediate drop in win rate and reward (switch cost), followed by an adaptation phase whose latency depends on historical inertia.
* **Hypothesis 4 (Random Opponent Baseline):** Against an independent, identically distributed (i.i.d.) uniform random opponent, no model can achieve a long-term expected win rate or prediction accuracy exceeding $1/3 \approx 33.33\%$.

---

## 3. Evaluation Setup and Opponent Scenarios

All agents are evaluated across five standardized opponent policies:

| Opponent Scenario | Description / Policy Distribution | Theoretical Exploitable Feature |
| :--- | :--- | :--- |
| **Random** | Uniform i.i.d. random selection: $P(R)=P(P)=P(S)=\frac{1}{3}$. | None (Nash equilibrium). Baseline sanity check. |
| **Biased (Rock-heavy)** | Fixed stationary distribution: $P(R)=0.7, P(P)=0.2, P(S)=0.1$. | Marginal frequency bias. |
| **Cyclic Pattern** | Strict transition order: $R \to P \to S \to R \dots$ | First-order conditional transition probability. |
| **Strategy Switch** | Round $1 \dots K$: Rock-heavy $(0.7, 0.2, 0.1)$.<br>Round $K+1 \dots N$: Scissors-heavy $(0.1, 0.2, 0.7)$. | Non-stationary distribution switch at round $K$. |
| **Win-Stay, Lose-Shift** | Round 1 is uniform random. Afterwards it repeats its previous move after a win or draw, and after a loss switches uniformly at random to one of the two other moves. | Dependence on the previous round's outcome, which is partly predictable from the opponent's own previous move. |

---

## 4. Agents Evaluated

1. **Random Baseline (`RandomAgent`):** Selects moves uniformly at random. Produces no explicit move predictions (`prediction = None`); its prediction accuracy is treated as undefined, not zero.
2. **Frequency Model (`FrequencyAgent`):** Maintains cumulative counts of observed opponent moves and counters the most frequent move $\operatorname{argmax}_{m} C(m)$, with ties broken uniformly at random.
3. **First-Order Markov Model (`MarkovAgent`):** Tracks transition frequencies $C(m_{t-1}, m_t)$. Conditioned on the opponent's previous move $m_{t-1}$, it predicts $\operatorname{argmax}_{m} C(m_{t-1}, m)$ and selects the corresponding counter-move. Falls back to global frequencies when no transition history exists.
4. **Decayed Markov Model (`DecayMarkovAgent`, $\gamma = 0.90$):** A first-order Markov model whose transition and global counts are multiplied by $\gamma \in (0, 1)$ before each new observation is added, so a move observed $j$ rounds ago has weight $\gamma^{j}$. Old evidence fades and the model can track strategy changes. With $\gamma = 0.90$ the effective memory is about $1/(1-\gamma) = 10$ rounds. It uses the same global-frequency fallback and random tie-breaking as the first-order model.
5. **Second-Order Markov Model (`Markov2Agent`):** Conditions on the opponent's last two moves and predicts $\operatorname{argmax}_{m} C(m_{t-2}, m_{t-1}, m)$. When that two-move context is unseen it falls back to first-order transitions, then to global frequencies. Ties are broken uniformly at random.

---

## 5. Prediction Timing and Fairness (No Data Leakage)

To maintain experimental validity:
* In round $t$, the agent receives `history = [m_1, ..., m_{t-1}]` and must commit to its action $a_t$ and prediction $\hat{m}_t$ **before** the opponent's current move $m_t$ is revealed.
* The opponent generates $m_t$.
* The round outcome is calculated: $\operatorname{outcome}(a_t, m_t) \in \{\text{win}, \text{draw}, \text{loss}\}$.
* Only after the outcome is settled does the agent receive $m_t$ via `agent.observe(m_t)`.
* Every agent-opponent pair is evaluated for identical round counts across deterministic seed schedules.

**Stateful agent contract.** Agents learn only through `observe()`; their model lives inside the agent object. `choose(history)` takes the history for interface compatibility but does not rebuild the model from it. Each round must therefore be exactly one `choose()` followed by exactly one `observe()` with the revealed move, and each match must use a fresh agent. Skipping `observe()` leaves the agent on stale state, and calling it twice double-counts a move. To inspect what an agent learned in a benchmark, replay the opponent moves of **one** match (one agent, opponent and seed) into a fresh agent. Concatenating several seeds' moves would create transitions between matches that never occurred. `experiment.match_opponent_moves` returns one match's moves, and the dashboard's Model Brain page uses it with a seed selector. The full contract is documented in `adaptive_rps/models.py`.

**Input validation.** `run_experiments` rejects invalid settings before any match runs: `rounds`, `seeds` and `rolling_window` must be at least 1, `switch_round` must satisfy $1 \le K < N$ so that both strategies are played, and `selected_agents` must be `None` (all agents) or a non-empty list of known agent names.

---

## 6. Metric Definitions

### 6.1 Game Outcome Metrics
* **Win Rate:**
  $$\text{Win Rate}_t = \frac{\sum_{i=1}^t \mathbb{I}(\text{outcome}_i = \text{win})}{t}$$
* **Average Reward:**
  $$\text{Reward}_t = \frac{\sum_{i=1}^t R_i}{t}, \quad \text{where } R_i = \begin{cases} +1 & \text{if win} \\ 0 & \text{if draw} \\ -1 & \text{if loss} \end{cases}$$
* **Rolling Win Rate ($W_k$):**
  $$\text{Rolling Win Rate}_t = \frac{\text{Wins in rounds } [t-k+1, t]}{\min(t, k)}$$

### 6.2 Prediction Metrics
* **Prediction Accuracy:** Calculated **strictly** on rounds where the model produced an explicit prediction:
  $$\text{Accuracy}_t = \frac{\sum_{i \in \mathcal{P}_t} \mathbb{I}(\hat{m}_i = m_i)}{|\mathcal{P}_t|}$$
  *Note:* The random baseline does not predict; its accuracy is reported as `NaN`.

### 6.3 Adaptation Metrics (for Strategy Switching)
* **Pre-Switch Win Rate:** Win rate for rounds $r \le K$.
* **Post-Switch Win Rate:** Win rate for rounds $r > K$.
* **Win Rate Drop:** $\Delta = \text{Win Rate}_{\text{pre}} - \text{Win Rate}_{\text{post}}$.
* **Adaptation Latency:** Number of rounds following the switch ($r - K$) until the agent's win rate has recovered. Let $W_k^{\text{post}}(r)$ be the win rate over the $k$ most recent rounds, defined only when all $k$ of them are post-switch ($r \ge K + k$). The latency is the smallest $r - K$ such that
  $$W_k^{\text{post}}(r') \ge \tau \quad \text{for all } r' \in [r,\ r + h - 1]$$
  with defaults $\tau = 0.50$ (recovery threshold), $k = 20$ (window) and $h = 10$ (sustain rounds). If no such round exists, latency is undefined (`NaN`).
  * *Why post-switch rounds only:* immediately after the switch, an ordinary rolling window is still filled with pre-switch outcomes, so an agent that was winning before the switch would appear to recover in one round. Consequently the smallest possible latency is $k$.
  * *Why a sustain requirement:* a non-learning agent can reach $\tau$ in a single window by chance. Requiring the level to hold for $h$ rounds reduces these false recoveries; the random baseline's remaining success rate is the noise floor against which the learning agents should be read.
* **Adaptation Success Rate:** Fraction of seeds in which a latency is defined.
* **Pre-/Post-Switch Prediction Accuracy:** Accuracy calculated only over explicit predictions made within the corresponding phase. Post-switch accuracy must not reuse cumulative match accuracy that includes pre-switch rounds.

### 6.4 Aggregation Across Seeds
* **Mean Performance:** $\bar{x} = \frac{1}{S} \sum_{s=1}^S x_s$
* **Sample Standard Deviation:** $s = \sqrt{\frac{1}{S-1} \sum_{s=1}^S (x_s - \bar{x})^2}$
* **95% Confidence Interval (Half-width):** a Student's $t$ interval for the mean across seeds,
  $$\text{CI}_{95} = t_{0.975,\,S-1} \cdot \frac{s}{\sqrt{S}}$$
  The $t$ critical value is used instead of the normal value 1.96 because the seed counts are small. For example, $t_{0.975,4} = 2.78$ at $S = 5$, so 1.96 would make the interval about 30% too narrow. The interval assumes the per-seed results are roughly normally distributed, and it is an approximation for bounded metrics such as win rate.
* **Single seed:** with $S = 1$, between-seed variability cannot be measured. The standard deviation and CI are reported as unavailable (`NaN`, an empty cell shown as "None" in the dashboard's results table), not as zero, which would wrongly suggest certainty. A metric that is undefined for every seed, such as the random baseline's prediction accuracy, also has no std or CI.

---

## 7. Reproduction Steps

### Running Tests
```powershell
python -m pytest
```

### Running Experiments via Python Script
```python
from adaptive_rps.experiment import run_experiments, summarize, evaluate_adaptation, export_results

# Execute reproducible multi-seed evaluation
results = run_experiments(rounds=300, seeds=5, switch_round=150)

# Generate aggregated summary with confidence intervals
summary = summarize(results)
print(summary)

# Evaluate non-stationary adaptation metrics
adaptation = evaluate_adaptation(results, switch_round=150, target_win_rate=0.50)
print(adaptation)

# Export machine-readable CSVs
export_results(results, output_dir="results", prefix="run_300r_5s")
```

Round-level results record each prediction, experiment seed, agent/opponent RNG seeds, rounds per match, and strategy switch round. The dashboard also provides a separate adaptation-summary CSV for strategy-switch runs.

### Launching the Interactive Dashboard
```powershell
streamlit run app.py
```

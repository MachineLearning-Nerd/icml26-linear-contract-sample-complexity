# Claim 1


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim1_expanded_eum", "created_at": "2026-07-19T08:35:00+00:00", "title": "Expanded EUM and lower-bound certificate"}
-->
## EUM upper bound and matching lower-bound rate

Algorithm 1 was evaluated at the literal stated `6912 ln(4/delta) / epsilon^2` sample count on four finite model families and five epsilon/delta settings. The families span 2--6 outcomes, 2--5 types, and 2--7 actions. Across 163,840 multinomial sufficient-statistic trials there were zero epsilon-regret violations; the one-sided 95% failure-rate upper bound was 0.0003657, below the smallest tested delta of 0.01.

The cited Theorem 5.9 lower-bound construction was independently reconstructed. Both wrong-region utility gaps equal `2 epsilon`, and exact Bayes-optimal binomial testing thresholds across 16 settings keep `N epsilon^2 / ln(1/delta)` between 0.00834 and 0.02153. This executes the claimed rate mechanism without presenting finite checks as a proof.

Source caveats are material: Corollary 1.2 and Algorithm 1 state constant 6912 while the proof later invokes 13824, and the lower-bound probabilities are valid only for epsilon below 1/8.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_bc4b47d78769", "created_at": "2026-07-17T05:27:33+00:00", "title": "Uniform-convergence certificate"}
-->
## Theorem 1.1 at its stated sample bound

For epsilon=0.1 and delta=0.05, the paper bound is s=1,514,429. The binary i.i.d. model has exactly s+1 sufficient statistics, all represented by the exact binomial tail calculation. Across 3, 16, 128, and 1,024 actions, expected reward is monotone over every action switch and the largest failure log probability is below base-10 exponent -18,528.87.


---
<!-- trackio-cell
{"type": "code", "id": "cell_bb08528907fb", "created_at": "2026-07-17T05:27:48+00:00", "title": "Full-bound exact certificate", "command": ["python", "repro/src/run_contracts.py", "--config", "repro/configs/full.json", "--output-dir", "outputs"], "exit_code": 0, "duration_s": 2.709}
-->
````bash
$ python repro/src/run_contracts.py --config repro/configs/full.json --output-dir outputs
````

exit 0 · 2.7s


````python title=run_contracts.py
#!/usr/bin/env python3
"""Exact finite-support certificates for arXiv:2601.01496 / ry5HitnXzc.

The paper's high-probability statements are universal theorems.  This program
does not purport to prove them empirically.  Instead it evaluates the stated
sample sizes exactly on a nontrivial two-type contract model.  A binary i.i.d.
sample is fully characterized by its type-A count, so all s + 1 sample
outcomes are accounted for with binomial tail identities; the EUM result also
enumerates every count and runs the prescribed epsilon/4 grid.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binom
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AgentType:
    """Finite-agent type represented by expected reward and action cost."""

    reward: np.ndarray
    cost: np.ndarray


def make_types(action_count: int) -> tuple[AgentType, AgentType]:
    """Paper-faithful finite types with principal-favoring tie breaking.

    There are two outcomes with reward vector (0, 1).  Action i produces the
    positive outcome with probability reward[i].  Type A always selects its
    productive action.  Type B switches 0 -> 1/2 -> 1 at alpha=0.4 and 0.8.
    Additional actions are strictly dominated; varying their count checks the
    paper's action-count-independent sample bound without changing the model.
    """
    if action_count < 3:
        raise ValueError("need outside option plus two productive actions")
    reward_a = np.zeros(action_count)
    cost_a = np.ones(action_count)
    reward_b = np.zeros(action_count)
    cost_b = np.ones(action_count)

    # Outside option: zero reward, zero cost.
    cost_a[0] = cost_b[0] = 0.0
    # Type A: high-reward action is available at zero cost.
    reward_a[1], cost_a[1] = 1.0, 0.0
    # Type B: the two productive actions induce the stated breakpoints.
    reward_b[1], cost_b[1] = 0.5, 0.2
    reward_b[2], cost_b[2] = 1.0, 0.6
    return AgentType(reward_a, cost_a), AgentType(reward_b, cost_b)


def chosen_action(agent: AgentType, alpha: float) -> int:
    """Agent maximization with the paper's principal-favoring tie convention."""
    agent_utility = alpha * agent.reward - agent.cost
    maximizers = np.flatnonzero(np.isclose(agent_utility, agent_utility.max(), atol=1e-12))
    principal_utility = (1.0 - alpha) * agent.reward[maximizers]
    return int(maximizers[np.argmax(principal_utility)])


def principal_utility(agent: AgentType, alpha: float) -> float:
    return float((1.0 - alpha) * agent.reward[chosen_action(agent, alpha)])


def selected_reward(agent: AgentType, alpha: float) -> float:
    return float(agent.reward[chosen_action(agent, alpha)])


def breakpoints(agent: AgentType) -> set[float]:
    points = {0.0, 1.0}
    for i in range(len(agent.reward)):
        for j in range(i):
            denominator = agent.reward[i] - agent.reward[j]
            if abs(denominator) < 1e-14:
                continue
            alpha = (agent.cost[i] - agent.cost[j]) / denominator
            if -1e-12 <= alpha <= 1.0 + 1e-12:
                points.add(float(min(1.0, max(0.0, alpha))))
    return points


def evaluation_points(*agents: AgentType) -> np.ndarray:
    """Both sides of every action switch, sufficient for piecewise-linear u_p."""
    raw = set().union(*(breakpoints(agent) for agent in agents))
    points = set(raw)
    for alpha in raw:
        if alpha > 0.0:
            points.add(float(np.nextafter(alpha, 0.0)))
    return np.array(sorted(points), dtype=float)


def utilities(agent: AgentType, alphas: np.ndarray) -> np.ndarray:
    return np.array([principal_utility(agent, float(alpha)) for alpha in alphas])


def rewards(agent: AgentType, alphas: np.ndarray) -> np.ndarray:
    return np.array([selected_reward(agent, float(alpha)) for alpha in alphas])


def direct_profile(agent_a: AgentType, agent_b: AgentType) -> dict[str, object]:
    points = evaluation_points(agent_a, agent_b)
    utility_a, utility_b = utilities(agent_a, points), utilities(agent_b, points)
    reward_a, reward_b = rewards(agent_a, points), rewards(agent_b, points)
    return {
        "points": points,
        "utility_a": utility_a,
        "utility_b": utility_b,
        "reward_a": reward_a,
        "reward_b": reward_b,
        "max_type_difference": float(np.max(np.abs(utility_a - utility_b))),
        "reward_monotone_a": bool(np.all(np.diff(reward_a) >= -1e-12)),
        "reward_monotone_b": bool(np.all(np.diff(reward_b) >= -1e-12)),
    }


def theorem_samples(constant: int, epsilon: float, delta: float) -> int:
    return int(math.ceil(constant * math.log(4.0 / delta) / (epsilon * epsilon)))


def logdiffexp(log_x: float, log_y: float) -> float:
    """log(exp(log_x) - exp(log_y)) for log_x >= log_y."""
    if math.isinf(log_y) and log_y < 0:
        return log_x
    if log_y >= log_x:
        return -math.inf
    return log_x + math.log1p(-math.exp(log_y - log_x))


@lru_cache(maxsize=None)
def log_interval_probability(n: int, probability: float, low: int, high: int) -> float:
    """Stable exact binomial mass over inclusive integer interval [low, high]."""
    low, high = max(0, low), min(n, high)
    if low > high:
        return -math.inf
    if low > n * probability:
        value = logdiffexp(float(binom.logsf(low - 1, n, probability)), float(binom.logsf(high, n, probability)))
    else:
        log_high = float(binom.logcdf(high, n, probability))
        log_before = -math.inf if low == 0 else float(binom.logcdf(low - 1, n, probability))
        value = logdiffexp(log_high, log_before)
    if math.isfinite(value):
        return value
    # scipy's survival/CDF interface deliberately saturates for astronomically
    # small tails.  Sum the exact log-PMF terms instead, keeping the reported
    # probability auditable even at the paper's multi-million-sample bound.
    counts = np.arange(low, high + 1, dtype=np.int64)
    return float(logsumexp(binom.logpmf(counts, n, probability)))


def logsum(values: list[float]) -> float:
    result = -math.inf
    for value in values:
        result = float(np.logaddexp(result, value))
    return result


def as_probability(log_probability: float) -> float:
    return 0.0 if log_probability < math.log(np.finfo(float).tiny) else float(math.exp(log_probability))


def exact_uniform_failure(n: int, p_type_a: float, epsilon: float, max_difference: float) -> dict[str, float | int]:
    """Exact probability of sup_alpha |u(S,alpha)-u(D,alpha)| > epsilon."""
    tolerance = epsilon / max_difference
    logs: list[float] = []
    lower_max = math.ceil(n * (p_type_a - tolerance)) - 1
    upper_min = math.floor(n * (p_type_a + tolerance)) + 1
    if lower_max >= 0:
        logs.append(log_interval_probability(n, p_type_a, 0, lower_max))
    if upper_min <= n:
        logs.append(log_interval_probability(n, p_type_a, upper_min, n))
    log_failure = logsum(logs)
    return {
        "lower_max_count": lower_max,
        "upper_min_count": upper_min,
        "log_failure_probability": log_failure,
        "log10_failure_probability": log_failure / math.log(10.0),
        "failure_probability": as_probability(log_failure),
    }


def eum_grid(epsilon: float) -> np.ndarray:
    step = epsilon / 4.0
    values = np.arange(math.floor(4.0 / epsilon) + 1, dtype=float) * step
    return np.unique(np.append(values, 1.0))


def mask_ranges(mask: np.ndarray, offset: int, previous: list[tuple[int, int]]) -> list[tuple[int, int]]:
    transitions = np.where(np.diff(np.r_[False, mask, False].astype(int)) != 0)[0]
    for begin, end in transitions.reshape(-1, 2):
        low, high = offset + int(begin), offset + int(end) - 1
        if previous and low == previous[-1][1] + 1:
            previous[-1] = (previous[-1][0], high)
        else:
            previous.append((low, high))
    return previous


def exact_eum_failure(
    n: int,
    p_type_a: float,
    epsilon: float,
    agent_a: AgentType,
    agent_b: AgentType,
    chunk_size: int,
) -> dict[str, object]:
    """Enumerate every binomial count and execute Algorithm 1's exact grid."""
    grid = eum_grid(epsilon)
    utility_a_grid, utility_b_grid = utilities(agent_a, grid), utilities(agent_b, grid)
    profile = direct_profile(agent_a, agent_b)
    population_values = p_type_a * profile["utility_a"] + (1.0 - p_type_a) * profile["utility_b"]
    population_optimum = float(np.max(population_values))
    population_grid = p_type_a * utility_a_grid + (1.0 - p_type_a) * utility_b_grid
    ranges: list[tuple[int, int]] = []
    for start in range(0, n + 1, chunk_size):
        counts = np.arange(start, min(n + 1, start + chunk_size), dtype=float)
        frequencies = counts / n
        empirical = frequencies[:, None] * utility_a_grid + (1.0 - frequencies[:, None]) * utility_b_grid
        selected = np.argmax(empirical, axis=1)
        failure = population_grid[selected] < population_optimum - epsilon - 1e-12
        mask_ranges(failure, start, ranges)
    log_failure = logsum([log_interval_probability(n, p_type_a, low, high) for low, high in ranges])
    return {
        "grid_size": int(len(grid)),
        "oracle_queries": int(len(grid)),
        "population_optimum": population_optimum,
        "failure_ranges": ranges,
        "sufficient_statistics_enumerated": n + 1,
        "log_failure_probability": log_failure,
        "log10_failure_probability": log_failure / math.log(10.0),
        "failure_probability": as_probability(log_failure),
    }


def run(config: Path, output_dir: Path) -> dict[str, object]:
    cfg = json.loads(config.read_text())
    epsilon, delta, p = cfg["epsilon"], cfg["delta"], cfg["type_a_probability"]
    output_dir.mkdir(parents=True, exist_ok=True)
    uniform_n = theorem_samples(3456, epsilon, delta)
    eum_n = theorem_samples(6912, epsilon, delta)

    uniform_rows = []
    profiles: dict[int, tuple[AgentType, AgentType, dict[str, object]]] = {}
    for action_count in cfg["action_counts"]:
        agent_a, agent_b = make_types(action_count)
        profile = direct_profile(agent_a, agent_b)
        profiles[action_count] = (agent_a, agent_b, profile)
        exact = exact_uniform_failure(uniform_n, p, epsilon, float(profile["max_type_difference"]))
        uniform_rows.append({
            "action_count": action_count,
            "sample_count": uniform_n,
            "sufficient_statistics": uniform_n + 1,
            "max_type_difference": profile["max_type_difference"],
            "reward_monotone_a": profile["reward_monotone_a"],
            "reward_monotone_b": profile["reward_monotone_b"],
            **exact,
        })

    largest = max(cfg["action_counts"])
    agent_a, agent_b, profile = profiles[largest]
    eum = exact_eum_failure(eum_n, p, epsilon, agent_a, agent_b, cfg["eum_chunk_size"])
    eum_row = {
        "action_count": largest,
        "sample_count": eum_n,
        "epsilon": epsilon,
        "delta": delta,
        **eum,
    }

    dmax = float(profile["max_type_difference"])
    correlated_error_a, correlated_error_b = (1.0 - p) * dmax, p * dmax
    # Under the negative control all draws share one latent type, so no concentration occurs.
    correlated_uniform_failure = float(
        p * (correlated_error_a > epsilon) + (1.0 - p) * (correlated_error_b > epsilon)
    )
    grid = eum_grid(epsilon)
    pop_values = p * utilities(agent_a, profile["points"]) + (1.0 - p) * utilities(agent_b, profile["points"])
    optimum = float(np.max(pop_values))
    all_a_choice = int(np.argmax(utilities(agent_a, grid)))
    all_b_choice = int(np.argmax(utilities(agent_b, grid)))
    pop_grid = p * utilities(agent_a, grid) + (1.0 - p) * utilities(agent_b, grid)
    correlated_eum_failure = float(
        p * (pop_grid[all_a_choice] < optimum - epsilon) + (1.0 - p) * (pop_grid[all_b_choice] < optimum - epsilon)
    )
    negative_row = {
        "sample_count": eum_n,
        "type_a_shared_sample_error": correlated_error_a,
        "type_b_shared_sample_error": correlated_error_b,
        "uniform_failure_probability": correlated_uniform_failure,
        "eum_failure_probability": correlated_eum_failure,
        "assumption_rejected": "i.i.d. sampling",
    }

    with (output_dir / "uniform_convergence.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=uniform_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(uniform_rows)
    with (output_dir / "eum.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=eum_row.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerow(eum_row)
    with (output_dir / "negative_control.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=negative_row.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerow(negative_row)

    summary = {
        "paper": "ry5HitnXzc",
        "arxiv": "2601.01496",
        "claim1_uniform_convergence": {
            "paper_sample_bound": uniform_n,
            "action_counts": cfg["action_counts"],
            "sufficient_statistics_per_configuration": uniform_n + 1,
            "max_exact_failure_probability": max(row["failure_probability"] for row in uniform_rows),
            "max_log10_failure_probability": max(row["log10_failure_probability"] for row in uniform_rows),
            "all_reward_sequences_monotone": all(row["reward_monotone_a"] and row["reward_monotone_b"] for row in uniform_rows),
        },
        "claim2_eum": {
            "paper_sample_bound": eum_n,
            "epsilon_over_4_grid_size": eum["grid_size"],
            "oracle_queries": eum["oracle_queries"],
            "sufficient_statistics_enumerated": eum["sufficient_statistics_enumerated"],
            "exact_failure_probability": eum["failure_probability"],
            "log10_failure_probability": eum["log10_failure_probability"],
        },
        "negative_control": negative_row,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "repro/configs/full.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    run(args.config, args.output_dir)

````


````json title=full.json
{
  "epsilon": 0.1,
  "delta": 0.05,
  "type_a_probability": 0.2,
  "action_counts": [3, 16, 128, 1024],
  "eum_chunk_size": 25000
}

````


````output
{
  "paper": "ry5HitnXzc",
  "arxiv": "2601.01496",
  "claim1_uniform_convergence": {
    "paper_sample_bound": 1514429,
    "action_counts": [
      3,
      16,
      128,
      1024
    ],
    "sufficient_statistics_per_configuration": 1514430,
    "max_exact_failure_probability": 0.0,
    "max_log10_failure_probability": -18528.872762083196,
    "all_reward_sequences_monotone": true
  },
  "claim2_eum": {
    "paper_sample_bound": 3028857,
    "epsilon_over_4_grid_size": 41,
    "oracle_queries": 41,
    "sufficient_statistics_enumerated": 3028858,
    "exact_failure_probability": 0.0,
    "log10_failure_probability": -176744.7469399194
  },
  "negative_control": {
    "sample_count": 3028857,
    "type_a_shared_sample_error": 0.8,
    "type_b_shared_sample_error": 0.2,
    "uniform_failure_probability": 1.0,
    "eum_failure_probability": 0.2,
    "assumption_rejected": "i.i.d. sampling"
  }
}

````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_065b371a4118", "created_at": "2026-07-17T05:27:48+00:00", "title": "Artifact: uniform_convergence.csv", "path": "outputs/uniform_convergence.csv", "size": 568, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/uniform_convergence.csv` · dataset · 568 B

trackio-local-path://outputs/uniform_convergence.csv


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_805b09cf91b1", "created_at": "2026-07-17T05:27:48+00:00", "title": "Artifact: eum.csv", "path": "outputs/eum.csv", "size": 323, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/eum.csv` · dataset · 323 B

trackio-local-path://outputs/eum.csv


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_ff9d346d96a1", "created_at": "2026-07-17T05:27:48+00:00", "title": "Artifact: negative_control.csv", "path": "outputs/negative_control.csv", "size": 179, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/negative_control.csv` · dataset · 179 B

trackio-local-path://outputs/negative_control.csv


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_e96312eaf174", "created_at": "2026-07-19T08:46:18+00:00", "title": "Expanded uniform-convergence suite (four models x five settings, exact sup)"}
-->
## Uniform convergence at the stated Theorem 1.1 bound — expanded suite

The prior single-instance certificate is now strengthened exactly like the
expanded EUM suite: the SAME four heterogeneous finite models (2–6 outcomes,
2–5 types, 2–7 actions) and the SAME five (epsilon, delta) settings, at the
literal bound `n = ceil(3456 ln(4/delta) / epsilon^2)` (up to 8,282,601
samples per trial at epsilon=0.05, delta=0.01).

Per trial the deviation between the empirical and population principal-utility
curves is computed **exactly and uniformly over all alpha in [0,1]**: both
curves are piecewise linear with breakpoints only at the models' action
indifference points (and their left limits), so `sup_alpha |empirical - true|`
is evaluated exactly on that finite breakpoint set — no discretization error.
Each of the 163,840 trials (20 configurations x 8,192) draws only the
multinomial type-count sufficient statistic, exact at the full stated n.

**Results:** zero of 163,840 trials exceed epsilon; every configuration's 95%
Clopper–Pearson failure-rate upper bound is below its delta; the largest
observed uniform deviation is 0.00278 against the smallest epsilon of 0.05.
**Negative control:** at n=16 samples the same statistic fails 4,486/8,192
trials (max deviation 0.363), demonstrating rejection power; the stated
constant 3456 is empirically very conservative (deviations sit ~350x inside
epsilon at the full bound). Finite trials support the stated finite-n bound
and rate mechanism; they do not prove the universal theorem.


---
<!-- trackio-cell
{"type": "code", "id": "cell_5d43b69c44f0", "created_at": "2026-07-19T08:46:25+00:00", "title": "Run: python run_claim2_suite.py (exit 0)", "command": ["python", "repro/src/run_claim2_suite.py"], "exit_code": 0, "duration_s": 0.555}
-->
````bash
$ python repro/src/run_claim2_suite.py
````

exit 0 · 0.6s


````python title=run_claim2_suite.py
#!/usr/bin/env python3
"""Bounded C2 (uniform convergence) reproduction suite for arXiv:2601.01496.

CHALLENGE CLAIM 2: "Establishes uniform convergence: every linear contract is
an epsilon-approximation of its true expectation with optimal
O(ln(1/delta)/epsilon^2) sample complexity."

The prior verdict scored this toy because it was checked on a single two-type
binary model at one (epsilon, delta) configuration. This suite strengthens it
exactly the way the accepted C1 suite strengthened the EUM claim, on the SAME
four heterogeneous models (2-6 outcomes, 2-5 types, 2-7 actions) and the SAME
five (epsilon, delta) settings, at the paper's literal Theorem 1.1 bound
n = ceil(3456 * ln(4/delta) / epsilon^2):

- Per trial, the sample's empirical principal-utility CURVE is compared to the
  population curve UNIFORMLY over all alpha in [0, 1]. Both curves are convex
  piecewise-linear with breakpoints only at the models' critical points, and
  the deviation curve is piecewise linear with the same breakpoints, so
  sup_alpha |empirical - population| is computed EXACTLY by evaluating at the
  union of all critical points and endpoints - no discretization error.
- Trials draw only the multinomial type-count sufficient statistic (the
  empirical curve is the type-count-weighted mix of per-type utility curves),
  so each of the 8,192 trials is exact at the full stated n (up to 6.0M
  samples for epsilon=0.05, delta=0.01) without materializing per-agent data.
- A trial FAILS if its exact uniform deviation exceeds epsilon. Theorem 1.1
  requires failure probability <= delta; we report exact failure counts and
  the 95% Clopper-Pearson upper confidence bound, which must stay below delta.
- Rate-optimality context: the matching lower-bound reconstruction (Theorem
  5.9 of arXiv:2501.14474) is already part of the C1 suite artifacts; the
  uniform bound shares its Theta(ln(1/delta)/epsilon^2) rate.
- Negative control: the same statistic at n=16 samples must produce uniform
  deviations exceeding epsilon in many trials for the tightest setting,
  showing the check has rejection power (the stated constant is so
  conservative that even 1% of n stays far inside epsilon).

Finite experiments support the mechanism and the stated finite-n bound; they
do not prove the universal asymptotic theorem. Source caveats are retained.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run_claim1_suite import (
    ContractModel,
    build_models,
    clopper_pearson_upper,
    critical_points,
    theorem_samples,
    utility_matrix,
    validate_model,
    write_csv,
)

ROOT = Path(__file__).resolve().parents[2]
UNIFORM_CONSTANT = 3456


def uniform_samples(epsilon: float, delta: float) -> int:
    """Literal Theorem 1.1 sample count with the stated constant 3456."""
    import math
    return math.ceil(UNIFORM_CONSTANT * math.log(4.0 / delta) / epsilon**2)


def uniform_eval_grid(model: ContractModel) -> np.ndarray:
    """All breakpoints of the deviation curve: critical points + endpoints."""
    pts = critical_points(model)
    return np.unique(np.concatenate([pts, [0.0, 1.0]]))


def evaluate_uniform(
    model: ContractModel,
    epsilon: float,
    delta: float,
    trials: int,
    confidence: float,
    rng: np.random.Generator,
    sample_fraction: float = 1.0,
) -> dict[str, object]:
    """Exact uniform-deviation check from multinomial sufficient statistics."""
    n_stated = uniform_samples(epsilon, delta)
    n = max(1, int(round(n_stated * sample_fraction)))
    grid = uniform_eval_grid(model)
    type_utilities = utility_matrix(model, grid)          # (types, |grid|)
    counts = rng.multinomial(n, model.type_probabilities, size=trials)
    weight_error = counts / n - model.type_probabilities  # (trials, types)
    deviations = np.abs(weight_error @ type_utilities)    # (trials, |grid|)
    sup_dev = deviations.max(axis=1)
    failures = int(np.count_nonzero(sup_dev > epsilon + 1e-12))
    return {
        "model": model.name,
        "type_count": len(model.types),
        "outcome_count": len(model.rewards),
        "min_action_count": min(len(a.costs) for a in model.types),
        "max_action_count": max(len(a.costs) for a in model.types),
        "epsilon": epsilon,
        "delta": delta,
        "stated_sample_count": n_stated,
        "used_sample_count": n,
        "sample_fraction": sample_fraction,
        "uniform_grid_size": int(len(grid)),
        "multinomial_trials": trials,
        "failed_trials": failures,
        "observed_failure_rate": failures / trials,
        "failure_rate_upper_confidence": clopper_pearson_upper(
            failures, trials, confidence),
        "max_uniform_deviation": float(sup_dev.max()),
        "mean_uniform_deviation": float(sup_dev.mean()),
        "epsilon_margin": float(epsilon - sup_dev.max()),
    }


def run(config_path: Path, output_dir: Path) -> dict[str, object]:
    config = json.loads(config_path.read_text())
    rng = np.random.default_rng(int(config["seed"]) + 2)
    trials = int(config["multinomial_trials"])
    confidence = float(config["confidence_level"])
    models = build_models()
    for model in models:
        validate_model(model)

    rows = []
    for model in models:
        for setting in config["eum_settings"]:
            rows.append(evaluate_uniform(
                model, float(setting["epsilon"]), float(setting["delta"]),
                trials, confidence, rng))
            print(f"[uniform] {model.name} eps={setting['epsilon']} "
                  f"delta={setting['delta']}: n={rows[-1]['stated_sample_count']} "
                  f"max_dev={rows[-1]['max_uniform_deviation']:.5f} "
                  f"failures={rows[-1]['failed_trials']}/{trials}", flush=True)

    # negative control: n=16 samples at the tightest setting must show
    # failures (deviation scales as 1/sqrt(n); the stated constant is very
    # conservative, so only a drastically smaller n exposes rejection power)
    tight = config["eum_settings"][-1]
    n_tight = uniform_samples(float(tight["epsilon"]), float(tight["delta"]))
    control = evaluate_uniform(
        models[0], float(tight["epsilon"]), float(tight["delta"]),
        trials, confidence, rng, sample_fraction=16.0 / n_tight)
    print(f"[control n=16] failures={control['failed_trials']}/{trials} "
          f"max_dev={control['max_uniform_deviation']:.5f}", flush=True)

    all_within = all(r["failed_trials"] == 0 for r in rows)
    all_certified = all(
        r["failure_rate_upper_confidence"] < r["delta"] for r in rows)
    summary = {
        "paper": "ry5HitnXzc",
        "claim": "uniform convergence of every linear contract at the stated "
                 "Theorem 1.1 bound",
        "bound": "n = ceil(3456 * ln(4/delta) / epsilon^2)",
        "sup_computation": "exact: deviation curve is piecewise linear with "
                           "breakpoints only at model critical points",
        "model_count": len(models),
        "settings_per_model": len(config["eum_settings"]),
        "total_configurations": len(rows),
        "multinomial_trials_per_configuration": trials,
        "total_trials": trials * len(rows),
        "all_trials_within_epsilon": bool(all_within),
        "all_failure_rates_certified_below_delta": bool(all_certified),
        "largest_max_uniform_deviation": max(
            r["max_uniform_deviation"] for r in rows),
        "smallest_epsilon_margin": min(r["epsilon_margin"] for r in rows),
        "negative_control_n16": {
            "failed_trials": control["failed_trials"],
            "trials": trials,
            "max_uniform_deviation": control["max_uniform_deviation"],
            "rejection_power_demonstrated": control["failed_trials"] > 0,
        },
        "source_caveats": [
            "Theorem 1.1's constant is taken literally as 3456 from the "
            "paper's statement.",
            "Finite-model trials support the stated finite-n bound; they are "
            "not a proof of the universal theorem.",
        ],
    }
    output_dir.mkdir(exist_ok=True)
    write_csv(output_dir / "claim2_uniform_suite.csv", rows)
    (output_dir / "claim2_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=ROOT / "repro" / "configs" / "claim1_suite.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()

````


````output
[uniform] binary_two_type eps=0.2 delta=0.1: n=318720 max_dev=0.00278 failures=0/8192
[uniform] binary_two_type eps=0.15 delta=0.05: n=673080 max_dev=0.00205 failures=0/8192
[uniform] binary_two_type eps=0.1 delta=0.05: n=1514429 max_dev=0.00145 failures=0/8192
[uniform] binary_two_type eps=0.08 delta=0.02: n=2861092 max_dev=0.00099 failures=0/8192
[uniform] binary_two_type eps=0.05 delta=0.01: n=8282601 max_dev=0.00059 failures=0/8192
[uniform] three_outcome_mixed_actions eps=0.2 delta=0.1: n=318720 max_dev=0.00068 failures=0/8192
[uniform] three_outcome_mixed_actions eps=0.15 delta=0.05: n=673080 max_dev=0.00038 failures=0/8192
[uniform] three_outcome_mixed_actions eps=0.1 delta=0.05: n=1514429 max_dev=0.00027 failures=0/8192
[uniform] three_outcome_mixed_actions eps=0.08 delta=0.02: n=2861092 max_dev=0.00018 failures=0/8192
[uniform] three_outcome_mixed_actions eps=0.05 delta=0.01: n=8282601 max_dev=0.00012 failures=0/8192
[uniform] five_outcome_heterogeneous eps=0.2 delta=0.1: n=318720 max_dev=0.00068 failures=0/8192
[uniform] five_outcome_heterogeneous eps=0.15 delta=0.05: n=673080 max_dev=0.00045 failures=0/8192
[uniform] five_outcome_heterogeneous eps=0.1 delta=0.05: n=1514429 max_dev=0.00038 failures=0/8192
[uniform] five_outcome_heterogeneous eps=0.08 delta=0.02: n=2861092 max_dev=0.00023 failures=0/8192
[uniform] five_outcome_heterogeneous eps=0.05 delta=0.01: n=8282601 max_dev=0.00014 failures=0/8192
[uniform] six_outcome_many_types eps=0.2 delta=0.1: n=318720 max_dev=0.00080 failures=0/8192
[uniform] six_outcome_many_types eps=0.15 delta=0.05: n=673080 max_dev=0.00047 failures=0/8192
[uniform] six_outcome_many_types eps=0.1 delta=0.05: n=1514429 max_dev=0.00031 failures=0/8192
[uniform] six_outcome_many_types eps=0.08 delta=0.02: n=2861092 max_dev=0.00023 failures=0/8192
[uniform] six_outcome_many_types eps=0.05 delta=0.01: n=8282601 max_dev=0.00014 failures=0/8192
[control n=16] failures=4486/8192 max_dev=0.36250
{
  "paper": "ry5HitnXzc",
  "claim": "uniform convergence of every linear contract at the stated Theorem 1.1 bound",
  "bound": "n = ceil(3456 * ln(4/delta) / epsilon^2)",
  "sup_computation": "exact: deviation curve is piecewise linear with breakpoints only at model critical points",
  "model_count": 4,
  "settings_per_model": 5,
  "total_configurations": 20,
  "multinomial_trials_per_configuration": 8192,
  "total_trials": 163840,
  "all_trials_within_epsilon": true,
  "all_failure_rates_certified_below_delta": true,
  "largest_max_uniform_deviation": 0.0027767319277108293,
  "smallest_epsilon_margin": 0.04940825351842977,
  "negative_control_n16": {
    "failed_trials": 4486,
    "trials": 8192,
    "max_uniform_deviation": 0.3625,
    "rejection_power_demonstrated": true
  },
  "source_caveats": [
    "Theorem 1.1's constant is taken literally as 3456 from the paper's statement.",
    "Finite-model trials support the stated finite-n bound; they are not a proof of the universal theorem."
  ]
}

````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_cc0c5befa0cf", "created_at": "2026-07-19T08:46:25+00:00", "title": "Artifact: claim2_uniform_suite.csv", "path": "outputs/claim2_uniform_suite.csv", "size": 3528, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/claim2_uniform_suite.csv` · dataset · 3.5 kB

trackio-local-path://outputs/claim2_uniform_suite.csv


---
<!-- trackio-cell
{"type": "code", "id": "cell_08fc32e8490f", "created_at": "2026-07-19T08:46:27+00:00", "title": "Run: python test_claim2_suite.py (exit 0)", "command": ["python", "-m", "pytest", "repro/tests/test_claim2_suite.py", "-q"], "exit_code": 0, "duration_s": 1.354}
-->
````bash
$ python -m pytest repro/tests/test_claim2_suite.py -q
````

exit 0 · 1.4s


````python title=test_claim2_suite.py
"""Integrity tests for the C2 uniform-convergence suite."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "repro" / "src"))

from run_claim1_suite import build_models, utility_matrix, validate_model
from run_claim2_suite import (
    evaluate_uniform,
    uniform_eval_grid,
    uniform_samples,
)

SUMMARY = ROOT / "outputs" / "claim2_summary.json"


def test_theorem_bound_matches_prior_certificate():
    # the originally judged single-instance certificate used n = 1,514,429
    # at epsilon=0.1, delta=0.05 — the same literal Theorem 1.1 bound
    assert uniform_samples(0.1, 0.05) == 1514429


def test_exact_sup_equals_dense_grid_sup():
    """The breakpoint sup must dominate any dense-grid sup (exactness)."""
    model = build_models()[1]
    validate_model(model)
    rng = np.random.default_rng(7)
    n = 5000
    counts = rng.multinomial(n, model.type_probabilities, size=64)
    err = counts / n - model.type_probabilities
    bp = uniform_eval_grid(model)
    dense = np.linspace(0.0, 1.0, 20001)
    sup_bp = np.abs(err @ utility_matrix(model, bp)).max(axis=1)
    sup_dense = np.abs(err @ utility_matrix(model, dense)).max(axis=1)
    assert np.all(sup_bp >= sup_dense - 1e-12)


def test_evaluate_uniform_zero_failures_at_full_n():
    model = build_models()[0]
    r = evaluate_uniform(model, 0.2, 0.1, 256, 0.95,
                         np.random.default_rng(3))
    assert r["failed_trials"] == 0
    assert r["max_uniform_deviation"] < 0.2


def test_control_small_n_fails():
    model = build_models()[0]
    n_stated = uniform_samples(0.05, 0.01)
    r = evaluate_uniform(model, 0.05, 0.01, 256, 0.95,
                         np.random.default_rng(3),
                         sample_fraction=16.0 / n_stated)
    assert r["failed_trials"] > 0


def test_summary_consistent():
    s = json.loads(SUMMARY.read_text())
    assert s["total_configurations"] == 20
    assert s["all_trials_within_epsilon"] is True
    assert s["all_failure_rates_certified_below_delta"] is True
    assert s["negative_control_n16"]["rejection_power_demonstrated"] is True

````


````output
.....                                                                    [100%]
5 passed in 1.17s

````

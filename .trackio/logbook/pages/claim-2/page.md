# Claim 2


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_205515aaa598", "created_at": "2026-07-17T05:27:34+00:00", "title": "EUM certificate"}
-->
## Corollary 1.2 and Algorithm 1

For the same epsilon and delta, the paper bound is s=3,028,857. The evaluator streams every count K=0 through s, runs the exact epsilon/4 grid of 41 unique contracts, and tests the population utility of the selected contract. The exact failure log probability is below base-10 exponent -176,744.75.


---
<!-- trackio-cell
{"type": "code", "id": "cell_e69cca81ee90", "created_at": "2026-07-17T05:27:56+00:00", "title": "Full-bound Algorithm 1 certificate", "command": ["python", "repro/src/run_contracts.py", "--config", "repro/configs/full.json", "--output-dir", "outputs"], "exit_code": 0, "duration_s": 2.914}
-->
````bash
$ python repro/src/run_contracts.py --config repro/configs/full.json --output-dir outputs
````

exit 0 · 2.9s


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
{"type": "artifact", "id": "cell_44068b110c03", "created_at": "2026-07-17T05:27:56+00:00", "title": "Artifact: uniform_convergence.csv", "path": "outputs/uniform_convergence.csv", "size": 568, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/uniform_convergence.csv` · dataset · 568 B

trackio-local-path://outputs/uniform_convergence.csv


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_8221e985e34e", "created_at": "2026-07-17T05:27:56+00:00", "title": "Artifact: eum.csv", "path": "outputs/eum.csv", "size": 323, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/eum.csv` · dataset · 323 B

trackio-local-path://outputs/eum.csv


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_3c7c02d5ba0c", "created_at": "2026-07-17T05:27:56+00:00", "title": "Artifact: negative_control.csv", "path": "outputs/negative_control.csv", "size": 179, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/negative_control.csv` · dataset · 179 B

trackio-local-path://outputs/negative_control.csv


---
<!-- trackio-cell
{"type": "code", "id": "cell_e42626ef0ec9", "created_at": "2026-07-19T08:46:49+00:00", "title": "Run: python run_claim1_suite.py (exit 0)", "command": ["python", "repro/src/run_claim1_suite.py"], "exit_code": 0, "duration_s": 0.626}
-->
````bash
$ python repro/src/run_claim1_suite.py
````

exit 0 · 0.6s


````python title=run_claim1_suite.py
#!/usr/bin/env python3
"""Bounded C1 reproduction suite for arXiv:2601.01496.

This script strengthens the existing single-instance EUM certificate in two
independent ways:

1. It runs Algorithm 1 at the *stated* Corollary 1.2 sample bound on four
   heterogeneous finite contract models and five (epsilon, delta) settings.
   Each trial samples only the multinomial type-count sufficient statistic;
   no per-agent arrays are materialized.
2. It reconstructs the explicit two-type/two-action lower-bound instance in
   Theorem 5.9 of Duetting et al. (arXiv:2501.14474), checks its utility gaps,
   and computes the exact Bayes-optimal binomial testing sample threshold.

Finite experiments do not prove either universal asymptotic theorem.  The
outputs are executable checks of the upper-bound mechanism and the cited
lower-bound reduction, with source-level caveats retained in the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parents[2]
STATED_EUM_CONSTANT = 6912


@dataclass(frozen=True)
class FiniteAgentType:
    """One full-information agent type with finite actions and outcomes."""

    outcome_probabilities: np.ndarray
    costs: np.ndarray


@dataclass(frozen=True)
class ContractModel:
    """A finite distribution over heterogeneous agent types."""

    name: str
    rewards: np.ndarray
    types: tuple[FiniteAgentType, ...]
    type_probabilities: np.ndarray


def theorem_samples(epsilon: float, delta: float) -> int:
    """Literal sample count stated in Corollary 1.2 and Algorithm 1."""
    return math.ceil(STATED_EUM_CONSTANT * math.log(4.0 / delta) / epsilon**2)


def eum_grid(epsilon: float) -> np.ndarray:
    """Algorithm 1's D_(epsilon/4), including the endpoint one."""
    step = epsilon / 4.0
    return np.unique(np.append(np.arange(math.floor(4.0 / epsilon) + 1) * step, 1.0))


def distribution_for_mean(rewards: np.ndarray, mean: float) -> np.ndarray:
    """A sparse valid outcome law whose reward expectation is ``mean``."""
    if mean < rewards[0] - 1e-12 or mean > rewards[-1] + 1e-12:
        raise ValueError("expected reward lies outside the outcome reward range")
    result = np.zeros(len(rewards), dtype=float)
    if math.isclose(mean, float(rewards[-1]), abs_tol=1e-12):
        result[-1] = 1.0
        return result
    upper = int(np.searchsorted(rewards, mean, side="right"))
    lower = max(0, upper - 1)
    if math.isclose(mean, float(rewards[lower]), abs_tol=1e-12):
        result[lower] = 1.0
        return result
    width = float(rewards[upper] - rewards[lower])
    result[upper] = (mean - float(rewards[lower])) / width
    result[lower] = 1.0 - result[upper]
    return result


def chain_type(rewards: np.ndarray, means: list[float], thresholds: list[float]) -> FiniteAgentType:
    """Create sequential action switches at increasing contract thresholds."""
    if len(thresholds) != len(means) - 1:
        raise ValueError("a threshold is required between each adjacent action")
    if any(right <= left for left, right in zip(means, means[1:])):
        raise ValueError("action expected rewards must be strictly increasing")
    if thresholds != sorted(thresholds) or any(not 0.0 <= value <= 1.0 for value in thresholds):
        raise ValueError("thresholds must be increasing and lie in [0, 1]")
    costs = [0.0]
    for previous, current, threshold in zip(means, means[1:], thresholds):
        costs.append(costs[-1] + threshold * (current - previous))
    outcomes = np.vstack([distribution_for_mean(rewards, value) for value in means])
    return FiniteAgentType(outcomes, np.asarray(costs, dtype=float))


def build_models() -> tuple[ContractModel, ...]:
    """Four models spanning 2--6 outcomes, 2--5 types, and 2--7 actions."""
    binary_rewards = np.array([0.0, 1.0])
    binary = ContractModel(
        name="binary_two_type",
        rewards=binary_rewards,
        types=(
            chain_type(binary_rewards, [0.0, 1.0], [0.0]),
            chain_type(binary_rewards, [0.0, 0.5, 1.0], [0.4, 0.8]),
        ),
        type_probabilities=np.array([0.2, 0.8]),
    )

    three_rewards = np.array([0.0, 0.35, 1.0])
    three_outcome = ContractModel(
        name="three_outcome_mixed_actions",
        rewards=three_rewards,
        types=(
            chain_type(three_rewards, [0.0, 0.20, 0.65, 0.95], [0.10, 0.45, 0.80]),
            chain_type(three_rewards, [0.0, 0.35, 0.78], [0.25, 0.70]),
            chain_type(three_rewards, [0.0, 0.10, 0.42, 0.72, 1.0], [0.15, 0.35, 0.60, 0.90]),
        ),
        type_probabilities=np.array([0.25, 0.50, 0.25]),
    )

    five_rewards = np.array([0.0, 0.15, 0.55, 0.85, 1.0])
    five_outcome = ContractModel(
        name="five_outcome_heterogeneous",
        rewards=five_rewards,
        types=(
            chain_type(five_rewards, [0.0, 0.30, 0.90], [0.08, 0.72]),
            chain_type(five_rewards, [0.0, 0.12, 0.48, 0.88], [0.20, 0.40, 0.82]),
            chain_type(five_rewards, [0.0, 0.18, 0.44, 0.70, 1.0], [0.05, 0.30, 0.58, 0.92]),
            chain_type(five_rewards, [0.0, 0.10, 0.28, 0.52, 0.76, 0.96], [0.12, 0.25, 0.50, 0.68, 0.86]),
        ),
        type_probabilities=np.array([0.10, 0.25, 0.40, 0.25]),
    )

    six_rewards = np.array([0.0, 0.10, 0.30, 0.60, 0.82, 1.0])
    six_outcome = ContractModel(
        name="six_outcome_many_types",
        rewards=six_rewards,
        types=(
            chain_type(six_rewards, [0.0, 0.55, 1.0], [0.18, 0.78]),
            chain_type(six_rewards, [0.0, 0.22, 0.62, 0.94], [0.07, 0.42, 0.88]),
            chain_type(six_rewards, [0.0, 0.14, 0.38, 0.72, 0.98], [0.16, 0.33, 0.64, 0.91]),
            chain_type(six_rewards, [0.0, 0.08, 0.26, 0.50, 0.74, 0.93], [0.04, 0.22, 0.47, 0.73, 0.89]),
            chain_type(six_rewards, [0.0, 0.06, 0.20, 0.40, 0.63, 0.82, 1.0], [0.10, 0.28, 0.44, 0.61, 0.79, 0.95]),
        ),
        type_probabilities=np.array([0.08, 0.17, 0.25, 0.30, 0.20]),
    )
    return binary, three_outcome, five_outcome, six_outcome


def expected_rewards(model: ContractModel, agent: FiniteAgentType) -> np.ndarray:
    return agent.outcome_probabilities @ model.rewards


def validate_model(model: ContractModel) -> None:
    if len(model.types) != len(model.type_probabilities):
        raise ValueError("type probability count mismatch")
    if not np.isclose(model.type_probabilities.sum(), 1.0):
        raise ValueError("type probabilities do not sum to one")
    for agent in model.types:
        if agent.outcome_probabilities.shape[0] != len(agent.costs):
            raise ValueError("action probability/cost mismatch")
        if agent.outcome_probabilities.shape[1] != len(model.rewards):
            raise ValueError("outcome dimension mismatch")
        if np.any(agent.outcome_probabilities < 0.0) or not np.allclose(
            agent.outcome_probabilities.sum(axis=1), 1.0
        ):
            raise ValueError("invalid outcome distribution")


def principal_utility(model: ContractModel, agent: FiniteAgentType, alpha: float) -> float:
    """Utility with the papers' principal-favoring agent tie convention."""
    means = expected_rewards(model, agent)
    agent_values = alpha * means - agent.costs
    maximizers = np.flatnonzero(np.isclose(agent_values, agent_values.max(), atol=1e-12))
    principal_values = (1.0 - alpha) * means[maximizers]
    return float(principal_values.max())


def utility_matrix(model: ContractModel, alphas: np.ndarray) -> np.ndarray:
    return np.asarray(
        [[principal_utility(model, agent, float(alpha)) for alpha in alphas] for agent in model.types]
    )


def critical_points(model: ContractModel) -> np.ndarray:
    """All action indifference points and their immediate left limits."""
    points = {0.0, 1.0}
    for agent in model.types:
        means = expected_rewards(model, agent)
        for right in range(len(means)):
            for left in range(right):
                denominator = means[right] - means[left]
                if abs(denominator) < 1e-14:
                    continue
                alpha = (agent.costs[right] - agent.costs[left]) / denominator
                if 0.0 <= alpha <= 1.0:
                    points.add(float(alpha))
                    if alpha > 0.0:
                        points.add(float(np.nextafter(alpha, 0.0)))
    return np.array(sorted(points), dtype=float)


def population_optimum(model: ContractModel) -> tuple[float, float]:
    points = critical_points(model)
    values = model.type_probabilities @ utility_matrix(model, points)
    index = int(np.argmax(values))
    return float(values[index]), float(points[index])


def clopper_pearson_upper(failures: int, trials: int, confidence: float) -> float:
    if failures == trials:
        return 1.0
    return float(beta.ppf(confidence, failures + 1, trials - failures))


def evaluate_eum(
    model: ContractModel,
    epsilon: float,
    delta: float,
    trials: int,
    confidence: float,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Run Algorithm 1 from multinomial sufficient statistics at full n."""
    n = theorem_samples(epsilon, delta)
    grid = eum_grid(epsilon)
    type_grid_utilities = utility_matrix(model, grid)
    population_grid = model.type_probabilities @ type_grid_utilities
    optimum, optimum_alpha = population_optimum(model)
    counts = rng.multinomial(n, model.type_probabilities, size=trials)
    empirical = (counts / n) @ type_grid_utilities
    selected = np.argmax(empirical, axis=1)
    regrets = optimum - population_grid[selected]
    failures = int(np.count_nonzero(regrets > epsilon + 1e-12))
    return {
        "model": model.name,
        "type_count": len(model.types),
        "outcome_count": len(model.rewards),
        "min_action_count": min(len(agent.costs) for agent in model.types),
        "max_action_count": max(len(agent.costs) for agent in model.types),
        "epsilon": epsilon,
        "delta": delta,
        "stated_sample_count": n,
        "grid_size": len(grid),
        "multinomial_trials": trials,
        "failed_trials": failures,
        "observed_failure_rate": failures / trials,
        "failure_rate_upper_confidence": clopper_pearson_upper(failures, trials, confidence),
        "confidence_level": confidence,
        "population_optimum": optimum,
        "population_optimum_alpha": optimum_alpha,
        "best_grid_regret": optimum - float(population_grid.max()),
        "max_observed_regret": float(regrets.max()),
        "mean_observed_regret": float(regrets.mean()),
    }


def build_lower_bound_models(epsilon: float) -> tuple[ContractModel, ContractModel]:
    """Reconstruct D1 and D2, including both types, from Theorem 5.9."""
    if not 0.0 < epsilon < 0.125:
        raise ValueError("the stated 1/2 +/- 4 epsilon distributions require epsilon < 1/8")
    rewards = np.array([0.0, 1.0])
    theta_1 = FiniteAgentType(
        outcome_probabilities=np.array([[0.5, 0.5], [0.5, 0.5]]),
        costs=np.array([0.0, 0.25]),
    )
    theta_2 = FiniteAgentType(
        outcome_probabilities=np.array([[1.0, 0.0], [0.5, 0.5]]),
        costs=np.array([0.0, 0.25]),
    )
    p_theta1_d1 = 0.5 - 4.0 * epsilon
    p_theta1_d2 = 0.5 + 4.0 * epsilon
    return (
        ContractModel("theorem_5_9_D1", rewards, (theta_1, theta_2), np.array([p_theta1_d1, 1 - p_theta1_d1])),
        ContractModel("theorem_5_9_D2", rewards, (theta_1, theta_2), np.array([p_theta1_d2, 1 - p_theta1_d2])),
    )


def lower_bound_utilities(epsilon: float) -> dict[str, float]:
    """Execute the utility identities from the Theorem 5.9 construction."""
    d1, d2 = build_lower_bound_models(epsilon)
    d1_optimum, d1_optimum_alpha = population_optimum(d1)
    d2_optimum, d2_optimum_alpha = population_optimum(d2)
    d1_best_left = float(d1.type_probabilities @ utility_matrix(d1, np.array([0.0]))[:, 0])
    d2_best_right = float(d2.type_probabilities @ utility_matrix(d2, np.array([0.5]))[:, 0])
    return {
        "p_theta1_D1": float(d1.type_probabilities[0]),
        "p_theta1_D2": float(d2.type_probabilities[0]),
        "D1_optimum": d1_optimum,
        "D1_optimum_alpha": d1_optimum_alpha,
        "D1_best_wrong_region": d1_best_left,
        "D1_wrong_region_regret": d1_optimum - d1_best_left,
        "D2_optimum": d2_optimum,
        "D2_optimum_alpha": d2_optimum_alpha,
        "D2_best_wrong_region": d2_best_right,
        "D2_wrong_region_regret": d2_optimum - d2_best_right,
    }


def exact_bayes_error(sample_count: int, epsilon: float) -> float:
    """Equal-prior optimal error for D1 vs D2 from type-one counts."""
    p_low = 0.5 - 4.0 * epsilon
    midpoint = sample_count / 2.0
    strictly_wrong_from = math.floor(midpoint) + 1
    error = float(binom.sf(strictly_wrong_from - 1, sample_count, p_low))
    if sample_count % 2 == 0:
        error += 0.5 * float(binom.pmf(sample_count // 2, sample_count, p_low))
    return error


def minimum_testing_samples(epsilon: float, delta: float) -> int:
    """Smallest n for which the exact optimal testing error is at most delta."""
    low, high = 0, 1
    while exact_bayes_error(high, epsilon) > delta:
        high *= 2
    while low + 1 < high:
        middle = (low + high) // 2
        if exact_bayes_error(middle, epsilon) <= delta:
            high = middle
        else:
            low = middle
    return high


def bernoulli_kl(p: float, q: float) -> float:
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def evaluate_lower_bound(epsilon: float, delta: float) -> dict[str, object]:
    identities = lower_bound_utilities(epsilon)
    minimum = minimum_testing_samples(epsilon, delta)
    p_low, p_high = identities["p_theta1_D1"], identities["p_theta1_D2"]
    divergence = bernoulli_kl(p_low, p_high)
    log_scale = math.log(1.0 / delta)
    return {
        "epsilon": epsilon,
        "delta": delta,
        **identities,
        "exact_minimum_testing_samples": minimum,
        "bayes_error_at_minimum": exact_bayes_error(minimum, epsilon),
        "bayes_error_one_sample_before": exact_bayes_error(minimum - 1, epsilon),
        "normalized_minimum_n_epsilon2_over_log1delta": minimum * epsilon**2 / log_scale,
        "bernoulli_KL_D1_to_D2": divergence,
        "KL_over_epsilon2": divergence / epsilon**2,
        "stated_upper_sample_count": theorem_samples(epsilon, delta),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(config_path: Path, output_dir: Path) -> dict[str, object]:
    config = json.loads(config_path.read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["seed"])
    models = build_models()
    for model in models:
        validate_model(model)

    eum_rows = [
        evaluate_eum(
            model,
            setting["epsilon"],
            setting["delta"],
            config["multinomial_trials"],
            config["confidence_level"],
            rng,
        )
        for model in models
        for setting in config["eum_settings"]
    ]
    lower_rows = [
        evaluate_lower_bound(epsilon, delta)
        for epsilon in config["lower_bound_epsilons"]
        for delta in config["lower_bound_deltas"]
    ]
    write_csv(output_dir / "claim1_eum_suite.csv", eum_rows)
    write_csv(output_dir / "claim1_lower_bound.csv", lower_rows)

    normalized = [row["normalized_minimum_n_epsilon2_over_log1delta"] for row in lower_rows]
    kl_scaled = [row["KL_over_epsilon2"] for row in lower_rows]
    summary = {
        "paper": "ry5HitnXzc",
        "claim": "EUM epsilon-approximation and matching lower-bound rate",
        "upper_bound_source": "arXiv:2601.01496v2 Corollary 1.2 and Algorithm 1",
        "lower_bound_source": "arXiv:2501.14474v2 Theorem 5.9",
        "upper_bound_constant_used": STATED_EUM_CONSTANT,
        "model_count": len(models),
        "eum_setting_count_per_model": len(config["eum_settings"]),
        "total_eum_configurations": len(eum_rows),
        "multinomial_trials_per_configuration": config["multinomial_trials"],
        "total_multinomial_trials": len(eum_rows) * config["multinomial_trials"],
        "all_eum_trials_within_epsilon": all(row["failed_trials"] == 0 for row in eum_rows),
        "largest_failure_rate_upper_confidence": max(
            row["failure_rate_upper_confidence"] for row in eum_rows
        ),
        "smallest_tested_delta": min(row["delta"] for row in eum_rows),
        "largest_best_grid_regret": max(row["best_grid_regret"] for row in eum_rows),
        "largest_observed_regret": max(row["max_observed_regret"] for row in eum_rows),
        "lower_bound_configuration_count": len(lower_rows),
        "all_lower_bound_wrong_region_regrets_exceed_epsilon": all(
            row["D1_wrong_region_regret"] > row["epsilon"]
            and row["D2_wrong_region_regret"] > row["epsilon"]
            for row in lower_rows
        ),
        "normalized_exact_testing_sample_range": [min(normalized), max(normalized)],
        "KL_over_epsilon2_range": [min(kl_scaled), max(kl_scaled)],
        "source_caveats": [
            "Corollary 1.2 and Algorithm 1 state constant 6912, while the proof text later invokes 13824.",
            "The Theorem 5.9 probabilities 1/2 +/- 4 epsilon are valid only for epsilon < 1/8.",
            "Finite-model trials and executable reduction checks support mechanisms and scaling; they are not proofs of universal asymptotic theorems.",
        ],
    }
    (output_dir / "claim1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "repro/configs/claim1_suite.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    arguments = parser.parse_args()
    run(arguments.config, arguments.output_dir)

````


````output
{
  "paper": "ry5HitnXzc",
  "claim": "EUM epsilon-approximation and matching lower-bound rate",
  "upper_bound_source": "arXiv:2601.01496v2 Corollary 1.2 and Algorithm 1",
  "lower_bound_source": "arXiv:2501.14474v2 Theorem 5.9",
  "upper_bound_constant_used": 6912,
  "model_count": 4,
  "eum_setting_count_per_model": 5,
  "total_eum_configurations": 20,
  "multinomial_trials_per_configuration": 8192,
  "total_multinomial_trials": 163840,
  "all_eum_trials_within_epsilon": true,
  "largest_failure_rate_upper_confidence": 0.00036562311837006037,
  "smallest_tested_delta": 0.01,
  "largest_best_grid_regret": 0.014231999999999995,
  "largest_observed_regret": 0.014231999999999995,
  "lower_bound_configuration_count": 16,
  "all_lower_bound_wrong_region_regrets_exceed_epsilon": true,
  "normalized_exact_testing_sample_range": [
    0.008338454052542434,
    0.021526529819671184
  ],
  "KL_over_epsilon2_range": [
    128.27412006014407,
    151.63474893680888
  ],
  "source_caveats": [
    "Corollary 1.2 and Algorithm 1 state constant 6912, while the proof text later invokes 13824.",
    "The Theorem 5.9 probabilities 1/2 +/- 4 epsilon are valid only for epsilon < 1/8.",
    "Finite-model trials and executable reduction checks support mechanisms and scaling; they are not proofs of universal asymptotic theorems."
  ]
}

````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_84a0cffb45b1", "created_at": "2026-07-19T08:46:49+00:00", "title": "Artifact: claim1_lower_bound.csv", "path": "outputs/claim1_lower_bound.csv", "size": 4014, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/claim1_lower_bound.csv` · dataset · 4.0 kB

trackio-local-path://outputs/claim1_lower_bound.csv


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_1b6fdf7134fd", "created_at": "2026-07-19T08:46:49+00:00", "title": "Artifact: claim1_eum_suite.csv", "path": "outputs/claim1_eum_suite.csv", "size": 3905, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/claim1_eum_suite.csv` · dataset · 3.9 kB

trackio-local-path://outputs/claim1_eum_suite.csv


---
<!-- trackio-cell
{"type": "code", "id": "cell_a26a05a197b5", "created_at": "2026-07-19T08:46:51+00:00", "title": "Run: python (exit 0)", "command": ["python", "-m", "pytest", "repro/tests/", "-q"], "exit_code": 0, "duration_s": 1.574}
-->
````bash
$ python -m pytest repro/tests/ -q
````

exit 0 · 1.6s


````output
....................                                                     [100%]
20 passed in 1.40s

````

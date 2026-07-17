# Claim 1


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

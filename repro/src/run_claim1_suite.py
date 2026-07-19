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

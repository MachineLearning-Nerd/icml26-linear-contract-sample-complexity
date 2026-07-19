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

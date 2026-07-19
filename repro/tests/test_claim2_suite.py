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

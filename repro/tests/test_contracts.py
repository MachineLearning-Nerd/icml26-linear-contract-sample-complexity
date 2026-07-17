import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "repro/src"))

from run_contracts import (
    chosen_action,
    direct_profile,
    eum_grid,
    exact_eum_failure,
    exact_uniform_failure,
    make_types,
    theorem_samples,
)


def test_principal_favoring_tie_selects_higher_reward_action():
    _, type_b = make_types(3)
    # At alpha=0.4, outside and the half-reward action tie for the agent.
    assert chosen_action(type_b, 0.4) == 1


@pytest.mark.parametrize("action_count", [3, 16, 128, 1024])
def test_expected_reward_is_monotone_across_all_switches(action_count):
    type_a, type_b = make_types(action_count)
    profile = direct_profile(type_a, type_b)
    assert profile["reward_monotone_a"]
    assert profile["reward_monotone_b"]
    assert profile["max_type_difference"] == pytest.approx(1.0)


def test_paper_constants_and_grid_cardinality():
    epsilon, delta = 0.1, 0.05
    assert theorem_samples(3456, epsilon, delta) == math.ceil(3456 * math.log(80) / 0.01)
    # Ceilings are applied after each theorem constant, so the doubled bound
    # may differ by one sample from twice the first rounded count.
    assert theorem_samples(6912, epsilon, delta) >= 2 * theorem_samples(3456, epsilon, delta) - 1
    assert len(eum_grid(epsilon)) == 41
    assert len(eum_grid(epsilon)) <= 6 / epsilon


def test_uniform_binomial_certificate_meets_delta_at_the_paper_bound():
    n = theorem_samples(3456, 0.1, 0.05)
    exact = exact_uniform_failure(n, 0.2, 0.1, 1.0)
    assert exact["log10_failure_probability"] < -100
    assert exact["failure_probability"] < 0.05


def test_eum_enumerates_all_binomial_counts_and_finds_expected_failure_tail():
    type_a, type_b = make_types(128)
    result = exact_eum_failure(1000, 0.2, 0.1, type_a, type_b, 137)
    assert result["sufficient_statistics_enumerated"] == 1001
    # The alpha=0 decision is population-suboptimal by 0.16 and occurs iff k/n >= 3/7.
    assert result["failure_ranges"] == [(429, 1000)]


def test_persisted_full_certificate_and_correlated_control():
    summary = json.loads((ROOT / "outputs/summary.json").read_text())
    claim1 = summary["claim1_uniform_convergence"]
    assert claim1["paper_sample_bound"] > 1_000_000
    assert claim1["all_reward_sequences_monotone"]
    assert claim1["max_log10_failure_probability"] < -100
    claim2 = summary["claim2_eum"]
    assert claim2["paper_sample_bound"] >= 2 * claim1["paper_sample_bound"] - 1
    assert claim2["epsilon_over_4_grid_size"] == 41
    assert summary["negative_control"]["uniform_failure_probability"] == pytest.approx(1.0)
    assert summary["negative_control"]["eum_failure_probability"] == pytest.approx(0.2)

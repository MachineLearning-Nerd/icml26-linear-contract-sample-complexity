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
from run_claim1_suite import (
    build_lower_bound_models,
    build_models,
    exact_bayes_error,
    lower_bound_utilities,
    minimum_testing_samples,
    population_optimum,
    principal_utility as suite_principal_utility,
    validate_model,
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


def test_claim1_suite_models_are_valid_and_structurally_diverse():
    models = build_models()
    assert len(models) == 4
    assert {len(model.rewards) for model in models} == {2, 3, 5, 6}
    assert {len(model.types) for model in models} == {2, 3, 4, 5}
    assert max(len(agent.costs) for model in models for agent in model.types) == 7
    for model in models:
        validate_model(model)
        optimum, alpha = population_optimum(model)
        assert 0.0 <= alpha <= 1.0
        assert 0.0 <= optimum <= 1.0


def test_theorem_5_9_lower_bound_types_switch_and_have_two_epsilon_gap():
    epsilon = 0.04
    identities = lower_bound_utilities(epsilon)
    assert identities["D1_wrong_region_regret"] == pytest.approx(2 * epsilon)
    assert identities["D2_wrong_region_regret"] == pytest.approx(2 * epsilon)

    # Reconstruct theta_2: action 0 has expected reward 0 and cost 0;
    # action 1 has expected reward 1/2 and cost 1/4, switching at alpha=1/2.
    lower_model = build_lower_bound_models(epsilon)[0]
    theta_2 = lower_model.types[1]
    assert suite_principal_utility(lower_model, theta_2, 0.49) == pytest.approx(0.0)
    assert suite_principal_utility(lower_model, theta_2, 0.50) == pytest.approx(0.25)


@pytest.mark.parametrize("epsilon,delta", [(0.01, 0.05), (0.02, 0.01), (0.04, 0.001)])
def test_exact_lower_bound_testing_threshold_is_minimal(epsilon, delta):
    minimum = minimum_testing_samples(epsilon, delta)
    assert exact_bayes_error(minimum, epsilon) <= delta
    assert exact_bayes_error(minimum - 1, epsilon) > delta


def test_persisted_claim1_suite_covers_full_bounds_and_lower_construction():
    summary = json.loads((ROOT / "outputs/claim1_summary.json").read_text())
    assert summary["total_eum_configurations"] == 20
    assert summary["total_multinomial_trials"] == 163_840
    assert summary["all_eum_trials_within_epsilon"]
    assert summary["largest_failure_rate_upper_confidence"] < summary["smallest_tested_delta"]
    assert summary["all_lower_bound_wrong_region_regrets_exceed_epsilon"]

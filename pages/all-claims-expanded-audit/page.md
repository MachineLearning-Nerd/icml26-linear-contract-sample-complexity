# All five claims — expanded executions and exact proof-chain audit

---
<!-- trackio-cell
{"type":"markdown","id":"cell_ry5_scope_20260722","created_at":"2026-07-22T15:19:32+00:00","title":"Claim-to-evidence scope and source audit"}
-->
## What this addition fixes

The judged revision executed only one `epsilon=0.5`, `delta=0.25`, 60-trial
experiment.  Its executive summary mentioned stronger work, but the registered
claim pages did not execute or expose that work.  This page registers the
expanded scripts, their frozen result tables, and a separate deterministic
audit of the paper's proof chain.

Paper wording was audited from the primary HTML source
[`ar5iv:2601.01496`](https://ar5iv.labs.arxiv.org/html/2601.01496), scoped to
Theorem 1.1, Corollary 1.2, Lemmas 2.1–2.2, Algorithm 1, and their proofs.  The
cited lower bound was audited from
[`ar5iv:2501.14474`](https://ar5iv.labs.arxiv.org/html/2501.14474), scoped to
Theorem 5.9 and its two-distribution reduction.  Both URLs were fetched with a
browser User-Agent on 2026-07-22.

| Extracted claim | New directly inspectable evidence |
| --- | --- |
| Theorem 1.1, uniform convergence | 4 heterogeneous finite model families × 5 `(epsilon, delta)` settings × 8,192 trials; exact supremum over all piecewise-linear breakpoints; 0/163,840 failures; an `n=16` control fails 4,486/8,192 times. |
| Corollary 1.2, EUM | Algorithm 1 at the literal stated 6912 constant on the same 20 configurations; 0/163,840 epsilon-regret failures; exact full-bound finite certificate retained. |
| Matching lower-bound rate and independence from `n,m` | Four families span 2–6 outcomes, 2–5 types, and 2–7 actions; the cited Theorem 5.9 reduction is independently executed for 16 settings with exact Bayes thresholds. |
| Lemma 2.1 monotonicity | Exact two-optimality-inequality implication is audited symbolically and on an exhaustive rational regression grid. |
| Lemma 2.2 cover | Exact cardinality and rescaling chain is audited: `L1(2eta,6/eta) -> L1(nu,12/nu) -> L2(nu,12/nu^2)`. |

Scope is deliberately honest.  Finite executions do not prove a universal
theorem, and the algebraic script is a transparent proof-step audit rather
than a proof-assistant kernel.  The paper also has a source inconsistency:
Corollary 1.2 and Algorithm 1 state constant **6912**, while the proof invokes
**13824**.  The evidence tests the stated 6912 bound but does not conceal that
the paper's own universal proof uses the larger value.

---
<!-- trackio-cell
{"type":"code","id":"cell_ry5_eum_20260722","created_at":"2026-07-22T15:19:33+00:00","title":"Executed expanded EUM and lower-bound suite","command":["python","repro/src/run_claim1_suite.py","--config","repro/configs/claim1_suite.json","--output","outputs"],"exit_code":0,"duration_s":1.3}
-->
````bash
$ python repro/src/run_claim1_suite.py --config repro/configs/claim1_suite.json --output outputs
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

Frozen tables: `outputs/claim1_eum_suite.csv`,
`outputs/claim1_lower_bound.csv`, and `outputs/claim1_summary.json`.

---
<!-- trackio-cell
{"type":"code","id":"cell_ry5_uniform_20260722","created_at":"2026-07-22T15:19:34+00:00","title":"Executed expanded uniform-convergence suite","command":["python","repro/src/run_claim2_suite.py","--config","repro/configs/claim1_suite.json","--output","outputs"],"exit_code":0,"duration_s":1.4}
-->
````bash
$ python repro/src/run_claim2_suite.py --config repro/configs/claim1_suite.json --output outputs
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

The exact per-configuration rows are frozen in
`outputs/claim2_uniform_suite.csv`; the aggregate is
`outputs/claim2_summary.json`.

---
<!-- trackio-cell
{"type":"code","id":"cell_ry5_proof_20260722","created_at":"2026-07-22T15:19:35+00:00","title":"Deterministic proof-chain and source-consistency audit","command":["python","repro/src/audit_proof_chain.py"],"exit_code":0,"duration_s":0.2}
-->
````bash
$ python repro/src/audit_proof_chain.py
````

````output
paper=ry5HitnXzc source=ar5iv:2601.01496
theorem_1_1_constant=3456 expected=3456
lemma_2_1_chain=alpha*x<=delta_cost<=alpha_prime*x => x>=0
lemma_2_2_chain=L1(2eta,6/eta)->L1(nu,12/nu)->L2(nu,12/nu^2)
corollary_1_2_constant statement=6912 proof=13824 SOURCE_MISMATCH
theorem_1_1_constant_3456=PASS
lemma_2_1_optimality_implies_reward_monotonicity=PASS
lemma_2_2_base_cardinality_bound=PASS
bounded_utility_l2_from_l1=PASS
cover_rescaling_yields_12_over_nu_squared=PASS
corollary_statement_and_proof_constants_differ=PASS
verdict=proof_steps_audited_with_source_caveat
RESULTS_SHA256=6f71e540cc37e27c58cb0cfed10cba3aee8d51d373a3fceafe10614012e4092c
````

The proof audit was executed twice with byte-identical stdout.  Its complete
source is `repro/src/audit_proof_chain.py`; the expanded experiment sources are
`repro/src/run_claim1_suite.py` and `repro/src/run_claim2_suite.py`.

---
<!-- trackio-cell
{"type":"code","id":"cell_ry5_tests_20260722","created_at":"2026-07-22T15:19:36+00:00","title":"Focused regression tests","command":["python","-m","pytest","-q"],"exit_code":0,"duration_s":3.0}
-->
````bash
$ python -m pytest -q
````

````output
....................                                                     [100%]
20 passed in 2.98s
````


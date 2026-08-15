# Claim-to-evidence map

Every entry below names the producer, the committed artifacts, the acceptance
rule, and the boundary of the result.

## Evidence flow

~~~text
paper source and explicit constants
  -> clean-room finite agent/type models
  -> exact utility curves and sufficient statistics
  -> claim runner + negative control
  -> CSV/JSON artifacts
  -> focused tests + final-state verifier
~~~

## Audit A — EUM / Corollary 1.2

Paper contract: with sample count s >= 6912 ln(4/delta) / epsilon², Algorithm 1
maximizes empirical utility over the epsilon/4 grid and returns an
epsilon-near-optimal linear contract.

Producer and implementation:

- Producer: repro/src/run_claim1_suite.py
- Model construction: build_models()
- EUM evaluator: evaluate_eum()
- Grid: eum_grid()
- Lower-bound reconstruction: build_lower_bound_models(),
  evaluate_lower_bound(), and exact_bayes_error()
- Regression tests: test_persisted_claim1_suite_covers_full_bounds_and_lower_construction()
  and the lower-bound tests in repro/tests/test_contracts.py

Committed artifacts:

- outputs/claim1_eum_suite.csv
- outputs/claim1_lower_bound.csv
- outputs/claim1_summary.json

Recorded result:

- 4 model families × 5 settings = 20 configurations
- 8,192 multinomial trials per configuration
- 163,840 total EUM trials
- zero observed epsilon-regret failures
- largest one-sided 95% failure-rate upper bound:
  0.00036562311837006037
- smallest tested delta: 0.01
- 16 lower-bound settings
- both lower-bound wrong-region regrets equal 2 epsilon

Verdict: **SUPPORTED — FINITE SUITE**. The exact sufficient statistic and
literal bound are audited on the registered models; this is not a proof of the
distribution-free Corollary 1.2.

## Audit B — uniform convergence / Theorem 1.1

Paper contract: at s >= 3456 ln(4/delta) / epsilon², every linear contract's
empirical utility is within epsilon of its population utility with probability
at least 1 - delta.

Producer and implementation:

- Producer: repro/src/run_claim2_suite.py
- Exact evaluation grid: uniform_eval_grid()
- Per-trial evaluator: evaluate_uniform()
- Regression tests: repro/tests/test_claim2_suite.py

The empirical and population utility curves are piecewise linear between
critical points. The producer evaluates the union of all critical points and
endpoints, so the reported supremum has no dense-grid discretization error.

Committed artifacts:

- outputs/claim2_uniform_suite.csv
- outputs/claim2_summary.json

Recorded result:

- 4 model families × 5 settings = 20 configurations
- 8,192 multinomial trials per configuration
- 163,840 total trials
- zero observed failures at the stated bound
- largest observed uniform deviation:
  0.0027767319277108293
- smallest epsilon margin:
  0.04940825351842977
- negative control at n=16: 4,486 failures of 8,192 and maximum deviation
  0.3625

Verdict: **SUPPORTED — FINITE SUITE**. The negative control demonstrates that
the evaluator can reject an under-sampled setting; neither result proves the
universal Theorem 1.1.

## Audit C — cited lower-bound reduction

The lower-bound producer reconstructs Theorem 5.9 of
[The Pseudo-Dimension of Contracts](https://arxiv.org/abs/2501.14474):
two agent types, two actions, a switch at alpha = 1/2, and distributions with
type probabilities 1/2 ± 4 epsilon.

The code checks the population utility gap in each wrong contract region and
computes the smallest sample count whose exact equal-prior Bayes error is at
most delta. The source construction is valid only when epsilon < 1/8.

Verdict: **SUPPORTED — FINITE REDUCTION**. The implementation reproduces the
selected reduction and its tested rate; it is not a replacement for the
source paper's lower-bound proof.

## Supporting proof-chain audits

### Lemma 2.1

verify_lemma_2_1_exact.py checks the identity obtained by adding the two
best-response inequalities at alpha and alpha-prime. It also checks exact
rational action models and rejects controls that omit a premise, reverse the
parameter order, or use non-best responses.

audit_lemma_2_1_exact.py provides an independent upper-envelope audit and a
planted lower-envelope negative control.

Verdict: **ALGEBRAIC AUDIT PASS** for the implemented proof step and its
registered regression domain.

### Lemma 2.2 and constants

audit_proof_chain.py checks:

- (2 × 12)² × 6 = 3456;
- the cover rescaling to 12 / nu²;
- the bounded-utility L2-from-L1 step;
- the explicit fact that the statement/algorithm constant 6912 differs from
  the 13824 constant used later in the proof text.

Verdict: **ARITHMETIC AUDIT PASS**, with the source discrepancy retained.

## Legacy single-model artifacts

run_contracts.py and outputs/summary.json preserve the original exact
two-type certificate. It enumerates 1,514,430 sufficient statistics for the
3456 bound and 3,028,858 for the EUM bound at its recorded configuration.
These files are historical supporting evidence, not a substitute for the
expanded suites above.

## What is not claimed

No finite execution proves a universal theorem. No official author code,
application dataset result, or author endorsement is claimed. The root
README, this map, and the committed outputs are the canonical audit surface;
the Trackio pages preserve the historical experiment logbook.

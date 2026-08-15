---
title: "ICML 2026 Reproduction — The Optimal Sample Complexity of Linear Contracts"
emoji: "🎯"
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
tags:
  - icml2026-repro
  - linear-contracts
  - sample-complexity
  - clean-room-audit
---

# icml26-linear-contract-sample-complexity

Independent ICML 2026 reproduction and evidence audit for
[*The Optimal Sample Complexity of Linear Contracts*](https://arxiv.org/abs/2601.01496).

Paper author: Mikael Møller Høgsgaard.

This repository is an independent, clean-room implementation of the
mathematical specification in the paper. It is not the authors' official code,
does not claim author affiliation, and does not imply author endorsement.

## What the paper does

The paper studies offline learning of an optimal linear contract when agent
types are drawn from an unknown distribution. A contract parameterized by
alpha in [0, 1] pays alpha times the outcome reward. The agent chooses a
best-response action, while the principal keeps the remaining share.

The main results are:

- Theorem 1.1: empirical principal utility converges uniformly over every
  linear contract with sample size proportional to
  ln(1/delta) / epsilon².
- Corollary 1.2 and Algorithm 1: empirical utility maximization (EUM) over
  the epsilon/4 grid returns an epsilon-optimal contract with the stated
  6912 ln(4/delta) / epsilon² bound.
- Lemma 2.1: the expected reward of a best-response action is
  non-decreasing in the contract parameter, enabling the paper's fine-grained
  cover construction.
- Theorem 5.9 of the cited lower-bound paper gives the matching
  ln(1/delta) / epsilon² dependence up to constants.

The current arXiv record is v3, revised 27 July 2026. The committed run
metadata identifies the source text used for the expanded suites as v2. The
current record still displays the 3456 Theorem 1.1 constant, the 6912 EUM
constant, and the same epsilon/4 grid. This repository therefore reports
which finite source-level checks were run; it does not present them as a
proof of the universal theorems.

## Evidence status

| Audit | Contract checked | Result | Evidence boundary |
| --- | --- | --- | --- |
| EUM / Corollary 1.2 | Stated 6912 bound, epsilon/4 grid, four heterogeneous model families | **SUPPORTED — FINITE SUITE** | 20 configurations and 163,840 multinomial trials; not a distribution-free proof |
| Uniform convergence / Theorem 1.1 | Exact supremum over the piecewise-linear utility curve at the stated 3456 bound | **SUPPORTED — FINITE SUITE** | 20 configurations and 163,840 trials; not a universal theorem proof |
| Matching lower-bound reconstruction | Theorem 5.9 two-type/two-action reduction and exact testing thresholds | **SUPPORTED — FINITE REDUCTION** | 16 parameter settings; the source reduction and tested rate are audited |
| Lemma 2.1 | Revealed-preference identity and best-response reward monotonicity | **ALGEBRAIC AUDIT PASS** | Exact symbolic identity plus rational regression checks |
| Lemma 2.2 and constants | Cover rescaling and 3456 arithmetic; 6912/13824 discrepancy | **ARITHMETIC AUDIT PASS** | Deterministic audit, not a proof assistant |

The word supported is deliberate: finite experiments and executable
certificates can expose implementation mistakes and validate selected
instances, but they cannot establish a theorem quantified over every
admissible agent-type distribution.

## How the claims are produced

The evidence path is:

~~~text
paper statements
  -> clean-room finite contract models
  -> exact per-type utility curves
  -> multinomial/binomial sufficient statistics
  -> claim runners and negative controls
  -> committed CSV/JSON artifacts
  -> focused tests and verify_final.py
~~~

| Claim or audit | Producer | Persisted evidence |
| --- | --- | --- |
| EUM and lower-bound reconstruction | repro/src/run_claim1_suite.py | outputs/claim1_eum_suite.csv, outputs/claim1_lower_bound.csv, outputs/claim1_summary.json |
| Uniform convergence | repro/src/run_claim2_suite.py | outputs/claim2_uniform_suite.csv, outputs/claim2_summary.json |
| Original single-model exact certificate | repro/src/run_contracts.py | outputs/summary.json, outputs/uniform_convergence.csv, outputs/eum.csv, outputs/negative_control.csv |
| Lemma 2.1 exact audit | repro/src/verify_lemma_2_1_exact.py and repro/src/audit_lemma_2_1_exact.py | Console certificates and corresponding Trackio pages |
| Lemma 2.2 and proof arithmetic | repro/src/audit_proof_chain.py | Deterministic console certificate and source caveat |
| Regression and negative controls | repro/tests/test_contracts.py and repro/tests/test_claim2_suite.py | Focused pytest result |

The complete producer-to-artifact map, including every limitation, is in
[CLAIM_EVIDENCE.md](CLAIM_EVIDENCE.md).

## Reproduce

The pinned environment is described by requirements.txt:

~~~bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
~~~

Run the focused tests:

~~~bash
python -m pytest -q repro/tests
~~~

Regenerate the committed evidence suites:

~~~bash
python repro/src/run_claim1_suite.py
python repro/src/run_claim2_suite.py
python repro/src/run_contracts.py
~~~

Run the deterministic structural audits:

~~~bash
python repro/src/verify_lemma_2_1_exact.py
python repro/src/audit_lemma_2_1_exact.py
python repro/src/audit_proof_chain.py
~~~

verify_final.py checks the published branch, repository URL, commit identity,
required artifacts, verdict fields, negative controls, and focused tests. It
does not silently regenerate the long suites:

~~~bash
python verify_final.py
~~~

## Repository layout

| Path | Purpose |
| --- | --- |
| repro/src/run_claim1_suite.py | Expanded EUM and lower-bound evidence producer |
| repro/src/run_claim2_suite.py | Expanded exact uniform-convergence producer |
| repro/src/run_contracts.py | Original exact binomial/EUM certificate |
| repro/src/verify_lemma_2_1_exact.py | Symbolic and rational Lemma 2.1 checks |
| repro/src/audit_lemma_2_1_exact.py | Independent upper-envelope audit |
| repro/src/audit_proof_chain.py | Constant, cover, and source-discrepancy audit |
| repro/tests/ | Focused regression tests and negative controls |
| outputs/ | Committed CSV/JSON evidence |
| pages/ and legacy-pages/ | Historical Trackio experiment logbook |
| docs/SOURCE_AUDIT.md | Source, scope, and limitation notes |
| CLAIM_EVIDENCE.md | Claim-to-code-to-artifact map |
| SOURCE_MANIFEST.md | Paper, dependency, and output provenance |
| BRANCH_AUDIT.md | Branch and identity normalization record |
| CITATION.cff | Citation metadata |
| verify_final.py | Fail-closed final-state verifier |

## Scope and limitations

- The implementation is clean-room; no official author implementation is
  bundled or claimed.
- The expanded suites use four finite model families, five EUM settings, and
  exact sufficient-statistic calculations. They do not cover every possible
  agent-type distribution.
- The lower-bound construction uses probabilities 1/2 ± 4 epsilon, so its
  tested epsilon values must satisfy epsilon < 1/8.
- Corollary 1.2 and Algorithm 1 state a 6912 constant, while the proof later
  invokes 13824. The artifact evaluates the stated algorithmic 6912 bound and
  records the discrepancy rather than silently choosing one.
- The historical Trackio pages include earlier single-instance runs. The
  root documents and committed expanded outputs are the canonical audit
  surface.
- No application-level empirical results are claimed.

## Citation and thanks

Please cite the paper and this independent audit when reusing the code or
evidence. See [CITATION.cff](CITATION.cff) and the BibTeX entries in
[SOURCE_MANIFEST.md](SOURCE_MANIFEST.md).

Thank you to Mikael Møller Høgsgaard for the clear problem formulation,
mathematical structure, and explicit constants that make an independent
clean-room audit possible. This repository records both the supporting
certificates and their limits so that the work can be checked honestly.

Maintained by [MachineLearning-Nerd](https://github.com/MachineLearning-Nerd).

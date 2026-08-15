# Source and scope audit

This repository separates paper statements, a clean-room implementation, and
finite executable evidence.

## Paper and source records

- Paper: [The Optimal Sample Complexity of Linear Contracts](https://arxiv.org/abs/2601.01496)
- OpenReview: [ry5HitnXzc](https://openreview.net/forum?id=ry5HitnXzc)
- Author: Mikael Møller Høgsgaard
- Current arXiv record: v3, revised 27 July 2026
- Expanded-suite source label: arXiv 2601.01496v2
- Official implementation: none located during the original repository audit

The current arXiv HTML continues to state 3456 for Theorem 1.1, 6912 for
Corollary 1.2 and Algorithm 1, and the epsilon/4 grid. The expanded output
metadata retains the v2 label because those runs were generated against that
source version. No finite run here is presented as a proof of the current
universal theorem.

The cited lower-bound source is [The Pseudo-Dimension of
Contracts](https://arxiv.org/abs/2501.14474), by Paul Duetting, Michal Feldman,
Tomasz Ponitka, and Ermis Soumalias. The public arXiv record has no v2; this
audit therefore refers to arXiv:2501.14474 without inventing a version suffix.

## Mathematical model

The paper defines a linear contract as alpha r for alpha in [0, 1]. An agent
chooses the action maximizing expected payment minus cost; ties are resolved
in the principal's favor. The principal receives the remaining share of the
expected reward.

The clean-room code models finite agent types, outcome distributions, action
costs, and the type distribution. It checks the expected-reward monotonicity
used by the paper, the theorem constants, the EUM epsilon/4 grid, and the
piecewise-linear utility curves.

## Expanded EUM and lower-bound audit

repro/src/run_claim1_suite.py evaluates the literal Corollary 1.2 and
Algorithm 1 bound 6912 ln(4/delta) / epsilon² on:

- four heterogeneous model families;
- five epsilon/delta settings;
- 20 total model/settings configurations;
- 8,192 multinomial sufficient-statistic trials per configuration;
- 163,840 total EUM trials.

The same producer reconstructs the two-type/two-action lower-bound instance
from Theorem 5.9. It checks both wrong-region regrets equal 2 epsilon and
computes exact Bayes-optimal binomial testing thresholds over 16 settings.

## Expanded uniform-convergence audit

repro/src/run_claim2_suite.py evaluates the literal Theorem 1.1 bound
3456 ln(4/delta) / epsilon² on the same 20 configurations and 163,840 trials.
For each trial it computes the supremum of the empirical-versus-population
utility deviation exactly at the union of model breakpoints; no dense-grid
approximation is used.

The n=16 negative control fails 4,486 of 8,192 trials and reaches maximum
uniform deviation 0.3625. This demonstrates rejection power and makes the
positive result less likely to be an always-success test.

## Exact structural audits

- verify_lemma_2_1_exact.py expands the revealed-preference identity with exact
  rational polynomial arithmetic and checks ordered parameter pairs.
- audit_lemma_2_1_exact.py independently treats best responses as the upper
  envelope of affine lines and rejects a planted lower-envelope control.
- audit_proof_chain.py checks the 3456 arithmetic, the cover rescaling, the
  bounded-utility norm step, and the 6912 versus 13824 source discrepancy.

These are algebraic and deterministic audits of the selected proof steps. They
are not a formal proof-assistant verification of the entire paper.

## Limitations retained

The 6912 constant is evaluated as stated by the algorithm even though the
proof later invokes 13824. The lower-bound probability construction requires
epsilon < 1/8. Finite models, exact tails, and negative controls support the
implementation and tested mechanisms but cannot establish a theorem quantified
over every admissible distribution. The application-level experiments are not
claimed as reproduced.

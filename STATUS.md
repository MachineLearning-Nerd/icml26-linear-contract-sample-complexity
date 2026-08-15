# Status — icml26-linear-contract-sample-complexity

Last updated: 2026-08-15

Repository role: independent ICML 2026 reproduction and evidence audit.

## Current verdicts

| Evidence track | Result | Boundary |
| --- | --- | --- |
| EUM / Corollary 1.2 | **SUPPORTED — FINITE SUITE** | 4 models × 5 settings × 8,192 multinomial trials; zero observed epsilon-regret failures and a largest 95% failure-rate upper bound of 0.00036562311837006037, below the smallest tested delta 0.01 |
| Uniform convergence / Theorem 1.1 | **SUPPORTED — FINITE SUITE** | Exact breakpoint supremum on the same 4 models × 5 settings × 8,192 trials; zero observed failures |
| Theorem 5.9 lower-bound reconstruction | **SUPPORTED — FINITE REDUCTION** | 16 exact two-type/two-action testing settings with wrong-region regret 2 epsilon |
| Lemma 2.1 and proof arithmetic | **AUDITED** | Exact algebraic identity, rational checks, cover rescaling, and explicit source-constant discrepancy |

These are reproduction verdicts for the committed finite evidence, not claims
that finite computation proves the paper's universal distribution-free
theorems.

## Source and implementation status

- Paper: *The Optimal Sample Complexity of Linear Contracts*
- Author: Mikael Møller Høgsgaard
- Paper record: [arXiv:2601.01496](https://arxiv.org/abs/2601.01496)
- OpenReview record: [ry5HitnXzc](https://openreview.net/forum?id=ry5HitnXzc)
- Current arXiv record: v3, revised 27 July 2026
- Expanded run metadata: arXiv v2 source text
- Official implementation: none located; this repository is clean-room
- Lower-bound source: [The Pseudo-Dimension of Contracts](https://arxiv.org/abs/2501.14474), Theorem 5.9

## Known caveats

1. The paper statement and Algorithm 1 use 6912, while the Corollary 1.2
   proof later invokes 13824. The finite EUM suite evaluates the stated 6912
   algorithmic bound and records the mismatch.
2. The lower-bound construction uses 1/2 ± 4 epsilon and is valid only for
   epsilon < 1/8.
3. The finite suites support selected mechanisms and constants; they do not
   prove universal asymptotic claims.
4. The historical Trackio logbook contains earlier single-instance pages.
   Root-level documentation and the expanded outputs are the canonical audit.

## Repository history

The original repository name was
icml26-repro-ry5HitnXzc-linear-contract-sample-complexity. It is normalized to
icml26-linear-contract-sample-complexity. The original single branch master is
normalized to main; the complete mapping and commit-identity policy are in
[BRANCH_AUDIT.md](BRANCH_AUDIT.md).

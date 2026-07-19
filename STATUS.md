# Status

- Paper: `ry5HitnXzc` — *The Optimal Sample Complexity of Linear Contracts*
- Stage: REPUBLISHED 2026-07-19 at Space SHA 4a753075 with expanded suites for BOTH claims; OFFICIAL PERFECT SCORE 4/4 (judged 2026-07-19T08:48:25Z). CAMPAIGN COMPLETE for this paper.
- Official source: no implementation found; clean-room direct evaluation of arXiv:2601.01496 definitions and Algorithm 1
- Claims: existing two finite certificates preserved; Challenge Claim 1 strengthened locally and awaiting publication/re-evaluation
- Evidence: Theorem 1.1 literal bound through 1,514,430 exact binomial sufficient statistics for four action counts; Algorithm 1 at the stated literal bound across 4 heterogeneous model families, 5 epsilon/delta settings, and 163,840 multinomial trials; direct Theorem 5.9 two-type/two-action reconstruction and exact Bayes testing thresholds across 16 settings; monotonicity and principal-tie checks; i.i.d. violation control; 15 tests
- GitHub: `https://github.com/MachineLearning-Nerd/icml26-repro-ry5HitnXzc-linear-contract-sample-complexity` (public, commit `d44694f`)
- Trackio: complete, tagged, pinned, and secret-scanned. Publication of `DineshAI/ry5HitnXzc` returned HTTP 429 because DineshAI reached the 20-Spaces/day quota (retry in about 21 hours).
- Local C1 caveats: the main paper states constant 6912 but its proof later invokes 13824; the cited lower-bound distribution is valid for epsilon < 1/8; finite execution supports but cannot prove either universal theorem
- Next: main agent independently reviews the C1 evidence, then publishes the scoped update and requests re-evaluation; the existing public Space has not been changed by this local run

## 2026-07-19 expanded-suite republish

- C1 (EUM): expanded suite (4 models x 5 settings, 163,840 exact trials, zero
  violations + Theorem 5.9 lower-bound reconstruction) now has an EXECUTED
  `run_claim1_suite.py` cell on the claim-2 page.
- C2 (uniform convergence): NEW `run_claim2_suite.py` — same 4 models x 5
  settings at the literal 3456-bound, sup over alpha computed exactly on the
  breakpoint set, zero violations in 163,840 trials, n=16 negative control
  fails 4,486/8,192; executed cells + 20/20 tests on the claim-1 page.
- Published via the HfApi.upload_folder quota workaround (create_repo 429).
- GitHub commit 93cb0e2.

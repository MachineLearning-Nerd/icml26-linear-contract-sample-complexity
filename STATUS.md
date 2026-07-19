# Status

- Paper: `ry5HitnXzc` — *The Optimal Sample Complexity of Linear Contracts*
- Stage: public GitHub complete; Trackio publication queued
- Official source: no implementation found; clean-room direct evaluation of arXiv:2601.01496 definitions and Algorithm 1
- Claims: existing two finite certificates preserved; Challenge Claim 1 strengthened locally and awaiting publication/re-evaluation
- Evidence: Theorem 1.1 literal bound through 1,514,430 exact binomial sufficient statistics for four action counts; Algorithm 1 at the stated literal bound across 4 heterogeneous model families, 5 epsilon/delta settings, and 163,840 multinomial trials; direct Theorem 5.9 two-type/two-action reconstruction and exact Bayes testing thresholds across 16 settings; monotonicity and principal-tie checks; i.i.d. violation control; 15 tests
- GitHub: `https://github.com/MachineLearning-Nerd/icml26-repro-ry5HitnXzc-linear-contract-sample-complexity` (public, commit `d44694f`)
- Trackio: complete, tagged, pinned, and secret-scanned. Publication of `DineshAI/ry5HitnXzc` returned HTTP 429 because DineshAI reached the 20-Spaces/day quota (retry in about 21 hours).
- Local C1 caveats: the main paper states constant 6912 but its proof later invokes 13824; the cited lower-bound distribution is valid for epsilon < 1/8; finite execution supports but cannot prove either universal theorem
- Next: main agent independently reviews the C1 evidence, then publishes the scoped update and requests re-evaluation; the existing public Space has not been changed by this local run

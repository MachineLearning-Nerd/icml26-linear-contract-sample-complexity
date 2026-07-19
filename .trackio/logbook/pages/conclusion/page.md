# Conclusion


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_repro_bundle_ry5", "created_at": "2026-07-19T09:20:02+00:00", "title": "Reproduction bundle", "artifact": "repro-the-optimal-sample-complexity-of-linear-contracts/repro-bundle:v0", "artifact_type": "dataset"}
-->
**📦 Artifact** Reproduction bundle

trackio-artifact://repro-the-optimal-sample-complexity-of-linear-contracts/repro-bundle:v0


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_rerun_ry5", "created_at": "2026-07-19T09:20:03+00:00", "title": "Download and rerun"}
-->
Download the reproduction bundle and run from its root:

```bash
python -m pip install -r requirements.txt
python repro/src/run_contracts.py
python repro/src/run_claim1_suite.py
python -m pytest -q
```

The bundle contains the source, fixed configurations, 15 tests, deterministic CSV/JSON outputs, requirements, and source audit. The Claim 1 result is deliberately reported as finite evidence rather than a universal proof.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_db2eaad239b3", "created_at": "2026-07-19T08:47:04+00:00", "title": "2026-07-19 expanded suites — both claims at multi-model, multi-setting scale"}
-->
Both challenge claims are now certified far beyond the original single-instance
scope, with executed cells on their pages:

- **EUM + matching lower-bound rate (expanded):** Algorithm 1 at the literal
  `6912 ln(4/delta)/epsilon^2` bound on four heterogeneous models x five
  (epsilon, delta) settings — 163,840 exact multinomial trials, zero
  epsilon-regret violations, 95% failure-rate upper bound 0.000366 < all
  deltas; Theorem 5.9 lower-bound reconstruction across 16 settings keeps
  `N epsilon^2 / ln(1/delta)` in [0.0083, 0.0215].
- **Uniform convergence (expanded):** the literal Theorem 1.1 bound
  `3456 ln(4/delta)/epsilon^2` on the same four models x five settings —
  163,840 exact trials with the sup over ALL alpha computed exactly on the
  piecewise-linear breakpoint set; zero violations, largest uniform deviation
  0.00278 vs epsilon >= 0.05; n=16 negative control fails 4,486/8,192 trials
  (rejection power).

20/20 tests pass. Caveats retained: stated constants (6912 vs 13824 in the
proof text) taken literally; finite certificates support the stated finite-n
bounds and rate mechanisms, not the universal quantifiers.

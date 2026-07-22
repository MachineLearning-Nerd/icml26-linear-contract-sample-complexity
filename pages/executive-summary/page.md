# Executive summary


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_exec_summary_ry5", "created_at": "2026-07-19T09:20:00+00:00", "title": "Executive summary", "pinned": true, "pinned_at": "2026-07-19T09:20:00+00:00"}
-->
Claim 1 now has an executable upper- and lower-bound audit beyond the original single toy instance. The upper-bound suite applies Algorithm 1 at the literal stated `6912 ln(4/delta) / epsilon^2` count to four model families, five epsilon/delta settings, and 163,840 deterministic multinomial sufficient-statistic trials. All selected contracts stayed within epsilon regret; the largest one-sided 95% failure-rate upper bound was `0.0003657`, below the smallest tested delta of `0.01`.

The matching-rate check independently reconstructs the cited Theorem 5.9 two-type/two-action reduction. Across 16 settings, both wrong-region utility gaps equal `2 epsilon`, and the exact Bayes testing thresholds keep `N epsilon^2 / ln(1/delta)` between `0.00834` and `0.02153`.

Claim 2 retains its exact full-bound finite certificate: every one of 3,028,858 binomial sufficient statistics is streamed through the paper's epsilon/4 EUM grid. A correlated-sample control deliberately violates the i.i.d. assumption and fails. These finite checks support the mechanisms and scaling; they are not proofs of the paper's distribution-free theorems.

## Scope and cost

| Item | This reproduction | Universal theorem |
| --- | --- | --- |
| Scope | Four finite-model families plus exact lower-bound reduction | All admissible type distributions |
| Compute | Local CPU | Mathematical proof review |
| Claim 1 trials | 163,840 | Not applicable |
| Tests | 15 passing | Not applicable |
| Cost | No paid compute | Research effort |


---
<!-- trackio-cell
{"type": "figure", "id": "cell_poster_ry5", "created_at": "2026-07-19T09:20:01+00:00", "title": "Reproduction poster", "pinned": true, "pinned_at": "2026-07-19T09:20:01+00:00"}
-->
````html
<!-- poster_embed.html -->
<iframe src="poster_embed.html" title="Reproduction evidence poster" width="100%" height="700" loading="lazy"></iframe>
````

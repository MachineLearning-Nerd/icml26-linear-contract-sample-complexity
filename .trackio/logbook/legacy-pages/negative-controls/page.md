# Negative controls


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_ee986a2519e9", "created_at": "2026-07-17T05:27:37+00:00", "title": "I.i.d. assumption violation"}
-->
## Correlated-sample falsification

A control makes every sample share one latent type instead of being i.i.d. It yields uniform-convergence failure probability 1.0 and EUM failure probability 0.2, both above delta=0.05. Tests also check the exact tie at alpha=0.4, grid cardinality, all switch-point reward monotonicity, and the independently predicted EUM failure range.


---
<!-- trackio-cell
{"type": "code", "id": "cell_6d2f88454604", "created_at": "2026-07-17T05:28:02+00:00", "title": "Unit and i.i.d.-violation controls", "command": ["pytest", "-q"], "exit_code": 0, "duration_s": 1.644}
-->
````bash
$ pytest -q
````

exit 0 · 1.6s


````output
.........                                                                [100%]
9 passed in 1.20s

````


---
<!-- trackio-cell
{"type": "dashboard", "id": "cell_4b7faede3821", "created_at": "2026-07-19T08:44:33+00:00", "title": "Dashboard: repro-the-optimal-sample-complexity-of-linear-contracts", "dashboard_project": "repro-the-optimal-sample-complexity-of-linear-contracts"}
-->
**🎯 Trackio dashboard** `repro-the-optimal-sample-complexity-of-linear-contracts`

trackio-local-dashboard://repro-the-optimal-sample-complexity-of-linear-contracts

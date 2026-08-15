# Source and provenance manifest

This repository distinguishes the paper records, the independent
implementation, and generated evidence.

## Paper records

| Field | Value |
| --- | --- |
| Title | *The Optimal Sample Complexity of Linear Contracts* |
| Author | Mikael Møller Høgsgaard |
| Current record | [arXiv 2601.01496](https://arxiv.org/abs/2601.01496), v3, revised 27 July 2026 |
| ICML/OpenReview record | [ry5HitnXzc](https://openreview.net/forum?id=ry5HitnXzc) |
| Expanded-suite source label | arXiv 2601.01496v2 |
| Official implementation | None located in the original source audit |

The expanded suites were generated against the v2 source label retained in
their JSON metadata. The current v3 arXiv record displays the same theorem and
algorithm constants used by the committed checks. No local paper-text
snapshot is bundled; the linked arXiv record is the authoritative citation
source.

## Lower-bound source

| Field | Value |
| --- | --- |
| Title | *The Pseudo-Dimension of Contracts* |
| Authors | Paul Duetting; Michal Feldman; Tomasz Ponitka; Ermis Soumalias |
| Source | [arXiv 2501.14474](https://arxiv.org/abs/2501.14474), Theorem 5.9 |

The public arXiv record has no v2. The repository therefore uses the
version-neutral identifier arXiv:2501.14474 in its corrected provenance.

## Implementation boundary

| Component | Source |
| --- | --- |
| Original exact two-type certificate | repro/src/run_contracts.py |
| Expanded EUM and lower-bound suite | repro/src/run_claim1_suite.py |
| Expanded uniform-convergence suite | repro/src/run_claim2_suite.py |
| Lemma 2.1 exact proof-step audit | repro/src/verify_lemma_2_1_exact.py |
| Independent envelope audit | repro/src/audit_lemma_2_1_exact.py |
| Cover and constant arithmetic audit | repro/src/audit_proof_chain.py |
| Focused regression tests | repro/tests/ |

All implementation code is clean-room work from the cited mathematical
specifications. No official author code is bundled or represented as having
been used.

## Environment

The repository pins NumPy 2.3.1, SciPy 1.15.3, and pytest 8.4.1 in
requirements.txt. The suites are CPU-only and use exact sufficient-statistic
enumeration or exact breakpoint evaluation rather than storing raw samples.

## Evidence artifacts

The following hashes are for the committed evidence consumed by the root
documentation and final verifier.

| Artifact | SHA-256 |
| --- | --- |
| outputs/claim1_eum_suite.csv | fdaaffb7bfcb296366b646e5091bb7b21d22c62c9deb509220bc6428604f5ec3 |
| outputs/claim1_lower_bound.csv | b4e98b769230c653b69573764ccc01ffa28045bc84e83ddef045072ed84f08bd |
| outputs/claim1_summary.json | 8f6116814938806b381baf7d629d6426d76fe7a26e3ec7639f82de991d0d9553 |
| outputs/claim2_uniform_suite.csv | 12d971cb737c02655af00a733f6241b9279ca93b0fa09f6cd4c21fd94ceebadd |
| outputs/claim2_summary.json | 0e8444fc15c2d4a8a9bca113a5f43a19a7c0446b3ed6d29ff707f527106b3481 |
| outputs/summary.json | cc1e7f0c039370d951b038fc9a51ba8a338ba9bfc2089d418e65e37c08cf77d7 |
| outputs/uniform_convergence.csv | a1ca54b88733606be964f25bc1a9f36158aafd105bcc6066ead92014392766a1 |
| outputs/eum.csv | 0e1497a5c53e29b03acdb1cc73c3819745bd3fcd763639003bdec91a619cc360 |
| outputs/negative_control.csv | 379694f1cf335d00a8a9310bfec9e0a92c82c0029fe8e405a43c3563ace0b131 |

Hashes were computed with shasum -a 256 before publication.

## Paper citation

~~~bibtex
@article{hogsgard2026optimal,
  title         = {The Optimal Sample Complexity of Linear Contracts},
  author        = {H{\o}gsgaard, Mikael M{\o}ller},
  journal       = {arXiv preprint arXiv:2601.01496},
  year          = {2026},
  doi           = {10.48550/arXiv.2601.01496},
  url           = {https://arxiv.org/abs/2601.01496}
}

@article{duetting2025pseudodimension,
  title         = {The Pseudo-Dimension of Contracts},
  author        = {Duetting, Paul and Feldman, Michal and Ponitka, Tomasz
                   and Soumalias, Ermis},
  journal       = {arXiv preprint arXiv:2501.14474},
  year          = {2025},
  doi           = {10.48550/arXiv.2501.14474},
  url           = {https://arxiv.org/abs/2501.14474}
}
~~~

## Attribution and thanks

MachineLearning-Nerd maintains this repository as an independent
reproduction and evidence audit. Thank you to Mikael Møller Høgsgaard for the
clear formulation, structural insight, and explicit sample-complexity
constants that made this clean-room audit possible. Thank you also to Paul
Duetting, Michal Feldman, Tomasz Ponitka, and Ermis Soumalias for the cited
lower-bound construction that the finite reduction reconstructs.

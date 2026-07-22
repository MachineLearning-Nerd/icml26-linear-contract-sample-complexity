# Claim 4 — exact universal audit of Lemma 2.1

## Result

**Verified at proof level.** For a fixed agent type \(\theta\), write
\(R_i=\sum_j f_{i,j}r_j\) for action \(i\)'s expected reward. Let
\(a=a^*(\theta,\alpha)\), \(a'=a^*(\theta,\alpha')\), and
\(\alpha'>\alpha\). Best-response optimality at the two contract parameters
gives

\[
  \alpha R_a-c_a \ge \alpha R_{a'}-c_{a'}, \qquad
  \alpha'R_{a'}-c_{a'} \ge \alpha'R_a-c_a.
\]

Adding the inequalities cancels both costs exactly:

\[
  (\alpha'-\alpha)(R_{a'}-R_a)\ge0.
\]

Since \(\alpha'-\alpha>0\), \(R_{a'}\ge R_a\). Equality covers
\(\alpha'=\alpha\). This is the paper's universal statement: the expected
reward of a best response is non-decreasing in the linear-contract parameter.
It does not depend on a sampled model, grid resolution, number of actions, or
number of outcomes.

The primary verifier expands the revealed-preference identity as an exact
multivariate polynomial and then regression-checks it on 4,368 rational action
models and 91,728 ordered parameter pairs. The independent auditor treats
best-response utilities as the upper envelope of affine lines and checks every
cross-parameter winner pair in 4,096 three-action envelopes. All arithmetic is
`fractions.Fraction`. Failing controls omit one optimality inequality, reverse
the parameter order, or supply actions that are not best responses.

## Primary verifier

```bash
python repro/src/verify_lemma_2_1_exact.py
```

```text
paper=arXiv:2601.01496
source_url=https://ar5iv.labs.arxiv.org/html/2601.01496
source_scope=Lemma 2.1 and Appendix A proof (Lemma A.1, equations 56-65)
source_sha256=11409a86269459733ed9af4cee7e04d74cefd8e83f8fcba14fba54c81a18b1d9
symbolic_revealed_preference_identity=true
exact_rational_models=4368
ordered_alpha_pairs_checked=91728
non_best_response_control_rejected=true
descending_alpha_control_rejected=true
one_inequality_control_rejected=true
all_checks_passed=true
```

## Independent auditor

```bash
python repro/src/audit_lemma_2_1_exact.py
```

```text
audit_method=independent upper-envelope slope ordering
three_action_envelopes=4096
cross_alpha_winner_pairs=210018
planted_bad_choice_rejected=true
audit_passed=true
```

## Source and scope

- Primary source: [ar5iv HTML for arXiv:2601.01496](https://ar5iv.labs.arxiv.org/html/2601.01496).
- Audited scope: Lemma 2.1 and its Appendix A restatement/proof as Lemma A.1,
  equations 56–65 in the HTML rendering.
- Fetched source SHA-256:
  `11409a86269459733ed9af4cee7e04d74cefd8e83f8fcba14fba54c81a18b1d9`.
- This is an algebraic certificate of Claim 4 only. It does not alter or make
  new assertions about the four other scored claims.

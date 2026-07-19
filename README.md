# Reproduction: The Optimal Sample Complexity of Linear Contracts

This is a CPU-only, clean-room executable certificate for the two scored claims in ICML 2026 paper `ry5HitnXzc` (arXiv:2601.01496).

## Challenge Claim 1 extension

The EUM/sample-complexity claim now has a separate multi-model certificate. At the literal `6912 ln(4/delta) / epsilon^2` sample count stated in Corollary 1.2 and Algorithm 1, it evaluates four finite model families over five `(epsilon, delta)` settings. The families span 2--6 outcomes, 2--5 agent types, and 2--7 actions per type. Sampling uses multinomial type-count sufficient statistics, so the largest 16,565,202-agent setting never creates per-agent arrays.

Across 20 configurations and 163,840 deterministic-seed trials, no selected contract exceeded epsilon regret. The one-sided 95% Clopper--Pearson upper bound was `0.0003657`, below the smallest tested `delta=0.01`; the largest observed regret was `0.014232`.

The cited lower bound is checked independently from Theorem 5.9 of [Dütting et al.](https://arxiv.org/abs/2501.14474). The code reconstructs its two types and two distributions, verifies the `2 epsilon` wrong-region utility gaps, and computes the exact Bayes-optimal binomial testing threshold for 16 `(epsilon, delta)` settings. The normalized quantity `N epsilon^2 / ln(1/delta)` stays between `0.00834` and `0.02153`, while the Bernoulli KL divergence divided by `epsilon^2` stays between `128.27` and `151.63`, directly exercising the claimed lower-bound rate.

These are finite executable checks, not proofs of the universal upper or lower bounds. The sources also have two relevant caveats: Corollary 1.2 and Algorithm 1 state constant `6912`, while the proof text later invokes `13824`; and the lower-bound probabilities `1/2 +/- 4 epsilon` are valid only when `epsilon < 1/8`.

## Results

1. **Uniform convergence at the paper bound — verified on an exact finite instance.** Theorem 1.1's stated bound with `epsilon=0.1`, `delta=0.05` is `s=1,514,429`. For four finite-agent models with 3, 16, 128, and 1,024 actions, every one of the `s+1=1,514,430` binary sufficient statistics is accounted for exactly. The largest computed failure log probability is below `log10=-18,528.87`, while the selected expected-reward sequences are monotone across every action switch.
2. **EUM at the paper bound — verified on an exact finite instance.** Corollary 1.2's stated bound is `s=3,028,857`. The released implementation enumerates all `3,028,858` binomial counts and runs Algorithm 1 on its prescribed `epsilon/4` grid. The grid has 41 distinct contracts/oracle queries (within the paper's `O(1/epsilon)` bound); the exact EUM-failure log probability is below `log10=-176,744.75`.

The negative control replaces i.i.d. samples with a single shared latent type. It produces uniform-convergence failure probability `1.0` and EUM failure probability `0.2`, correctly rejecting the theorem's i.i.d. assumption.

## Run

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python repro/src/run_contracts.py
python repro/src/run_claim1_suite.py
pytest -q
```

Raw [uniform-convergence](outputs/uniform_convergence.csv), [single-instance EUM](outputs/eum.csv), [multi-model EUM](outputs/claim1_eum_suite.csv), [lower-bound](outputs/claim1_lower_bound.csv), and [negative-control](outputs/negative_control.csv) records are generated with [summary.json](outputs/summary.json) and [claim1_summary.json](outputs/claim1_summary.json).

## Scope

The paper proves distribution-free, universal high-probability theorems. A finite computation cannot establish those proofs. This artifact instead implements the exact finite-agent definitions, paper constants, principal-favoring tie rule, and Algorithm 1 grid; it analytically sums all binomial sufficient statistics for a nontrivial finite distribution at the literal theorem sample sizes. The result is direct evidence for the guarantees' mechanisms and constants, not an empirical claim to prove their universal statements. No official code was released or used.

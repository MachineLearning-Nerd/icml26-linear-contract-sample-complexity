# Reproduction: The Optimal Sample Complexity of Linear Contracts

This is a CPU-only, clean-room executable certificate for the two scored claims in ICML 2026 paper `ry5HitnXzc` (arXiv:2601.01496).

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
pytest -q
```

Raw [uniform-convergence](outputs/uniform_convergence.csv), [EUM](outputs/eum.csv), and [negative-control](outputs/negative_control.csv) records are generated with [summary.json](outputs/summary.json).

## Scope

The paper proves distribution-free, universal high-probability theorems. A finite computation cannot establish those proofs. This artifact instead implements the exact finite-agent definitions, paper constants, principal-favoring tie rule, and Algorithm 1 grid; it analytically sums all binomial sufficient statistics for a nontrivial finite distribution at the literal theorem sample sizes. The result is direct evidence for the guarantees' mechanisms and constants, not an empirical claim to prove their universal statements. No official code was released or used.

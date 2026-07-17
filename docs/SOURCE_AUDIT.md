# Source and scope audit

- Paper: *The Optimal Sample Complexity of Linear Contracts*, OpenReview `ry5HitnXzc`, arXiv:2601.01496.
- Official implementation: none located.  A GitHub repository-title search returned no project.
- Reproduction method: clean-room implementation of the finite-agent model, Theorem 1.1 / Corollary 1.2 constants, and Algorithm 1 from the paper.

The paper defines a linear contract as `alpha r` for `alpha` in `[0,1]`.  An agent chooses the action maximizing expected payment minus cost; ties are resolved in the principal's favor.  `run_contracts.py` implements these rules directly.  Its two outcomes have reward vector `(0,1)`, and two finite agent types create action changes at `alpha=0.4` and `alpha=0.8`.  The type-A expected reward is always at least the type-B reward; the program evaluates both sides of each breakpoint and confirms the paper's monotonic expected-reward property.

For Theorem 1.1, the paper gives `s >= 3456 ln(4/delta) / epsilon^2`; for Corollary 1.2 it gives `s >= 6912 ln(4/delta) / epsilon^2` and evaluates the discrete `epsilon/4` grid.  With a binary type distribution, each i.i.d. sample sequence is summarized exactly by its number of type-A observations.  The uniform error is therefore `|K/s-p|` times the directly enumerated maximum type-utility difference.  The code calculates the exact binomial tail in log space; when the library survival function saturates, it independently sums log-PMF values, so extremely small but finite probabilities remain reportable.

The EUM certificate does not infer its result from uniform convergence: it streams every `K=0,...,s`, computes all prescribed grid utilities, applies the EUM argmax, and sums the exact probability of the resulting population-suboptimal ranges.  The correlated-sample negative control deliberately violates i.i.d. sampling and fails, demonstrating that the positive result is not obtained by a vacuous always-success test.

This does not empirically prove the paper's distribution-free theorems.  It is an exact full-bound finite instance that makes their definitions, sample constants, tie convention, monotonicity mechanism, and i.i.d. boundary condition auditable.

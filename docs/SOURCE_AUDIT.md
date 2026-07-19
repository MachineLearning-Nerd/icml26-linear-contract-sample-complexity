# Source and scope audit

- Paper: *The Optimal Sample Complexity of Linear Contracts*, OpenReview `ry5HitnXzc`, arXiv:2601.01496.
- Official implementation: none located.  A GitHub repository-title search returned no project.
- Reproduction method: clean-room implementation of the finite-agent model, Theorem 1.1 / Corollary 1.2 constants, and Algorithm 1 from the paper.

The paper defines a linear contract as `alpha r` for `alpha` in `[0,1]`.  An agent chooses the action maximizing expected payment minus cost; ties are resolved in the principal's favor.  `run_contracts.py` implements these rules directly.  Its two outcomes have reward vector `(0,1)`, and two finite agent types create action changes at `alpha=0.4` and `alpha=0.8`.  The type-A expected reward is always at least the type-B reward; the program evaluates both sides of each breakpoint and confirms the paper's monotonic expected-reward property.

For Theorem 1.1, the paper gives `s >= 3456 ln(4/delta) / epsilon^2`; for Corollary 1.2 it gives `s >= 6912 ln(4/delta) / epsilon^2` and evaluates the discrete `epsilon/4` grid.  With a binary type distribution, each i.i.d. sample sequence is summarized exactly by its number of type-A observations.  The uniform error is therefore `|K/s-p|` times the directly enumerated maximum type-utility difference.  The code calculates the exact binomial tail in log space; when the library survival function saturates, it independently sums log-PMF values, so extremely small but finite probabilities remain reportable.

The EUM certificate does not infer its result from uniform convergence: it streams every `K=0,...,s`, computes all prescribed grid utilities, applies the EUM argmax, and sums the exact probability of the resulting population-suboptimal ranges.  The correlated-sample negative control deliberately violates i.i.d. sampling and fails, demonstrating that the positive result is not obtained by a vacuous always-success test.

This does not empirically prove the paper's distribution-free theorems.  It is an exact full-bound finite instance that makes their definitions, sample constants, tie convention, monotonicity mechanism, and i.i.d. boundary condition auditable.

## Challenge Claim 1: expanded EUM and lower-bound audit

The challenge claim combines Corollary 1.2's EUM upper bound with the lower bound it cites. The expanded certificate therefore keeps the two sources and two checks separate:

- arXiv:2601.01496v2, Corollary 1.2 and Algorithm 1 state `s >= 6912 ln(4/delta) / epsilon^2` and the `epsilon/4` grid. `run_claim1_suite.py` runs that literal stated count for five epsilon/delta settings on four distributions whose models have 2--6 outcomes, 2--5 types, and heterogeneous 2--7-action structures. Each trial draws a multinomial type-count vector, which is a sufficient statistic for all empirical grid utilities.
- arXiv:2501.14474v2, Theorem 5.9 constructs two two-action types. Type 1 always yields expected reward `1/2`; type 2 switches from reward `0` to `1/2` at `alpha=1/2`. Its two type distributions use Type-1 probabilities `1/2 - 4 epsilon` and `1/2 + 4 epsilon`. The implementation checks both wrong-region regrets equal `2 epsilon`, then computes the exact Bayes error of distinguishing the corresponding binomials and the smallest sample count attaining each delta.

The lower-bound computation is not a replacement proof. Its purpose is to execute the paper's reduction and verify that the exact distinguishing thresholds have constant-order `N epsilon^2 / ln(1/delta)` over the tested range. Likewise, observing no failures at the very conservative stated EUM constant supports the finite models but cannot establish a distribution-free theorem.

Two source-level limitations are recorded rather than silently repaired. First, the main paper's Corollary 1.2 and Algorithm 1 state constant `6912`, but the proof later invokes `13824`; this artifact evaluates the stated algorithmic bound. Second, probabilities `1/2 +/- 4 epsilon` in Theorem 5.9 require `epsilon < 1/8`, so the lower-bound grid is restricted to `epsilon <= 0.08`.

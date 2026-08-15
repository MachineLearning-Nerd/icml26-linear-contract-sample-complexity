# Branch and history audit

The original repository had one branch:

- former branch: master
- pre-normalization tip: 25219da5dbe0d37556d7393f6525fe85f523a22a
- role: all implementation, Trackio logbook, evidence, and history

The branch is normalized to main. There are no separate experiment branches
to preserve or rename.

| Final branch | Former branch | Role |
| --- | --- | --- |
| main | master | Public clean-room implementation, committed evidence, documentation, and final verifier |

## Naming policy

- main is the only public/default branch.
- No legacy master or internal orx branch remains.
- Claim separation is represented by producer scripts, output artifacts, and
  documentation rather than undocumented branch names.

## Repository policy

- Former repository:
  icml26-repro-ry5HitnXzc-linear-contract-sample-complexity
- Final repository:
  icml26-linear-contract-sample-complexity
- Final URL:
  https://github.com/MachineLearning-Nerd/icml26-linear-contract-sample-complexity

## Commit identity policy

All reachable final commits must use:

~~~text
MachineLearning-Nerd <MachineLearning-Nerd@users.noreply.github.com>
~~~

verify_final.py checks both author and committer identity across local refs.

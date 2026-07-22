#!/usr/bin/env python3
"""Independent finite-envelope audit of Lemma 2.1, arXiv:2601.01496."""

from fractions import Fraction as F
from itertools import product


def winners(lines, alpha):
    values = tuple(alpha * reward - cost for reward, cost in lines)
    ceiling = max(values)
    return tuple(i for i, value in enumerate(values) if value == ceiling)


def main() -> int:
    levels = tuple(F(i, 3) for i in range(4))
    alphas = tuple(F(i, 8) for i in range(9))
    envelopes = winner_pairs = 0
    for flat in product(levels, repeat=6):
        lines = ((flat[0], flat[1]), (flat[2], flat[3]), (flat[4], flat[5]))
        envelopes += 1
        for left_pos, left_alpha in enumerate(alphas[:-1]):
            for right_alpha in alphas[left_pos + 1:]:
                for left in winners(lines, left_alpha):
                    for right in winners(lines, right_alpha):
                        left_reward, left_cost = lines[left]
                        right_reward, right_cost = lines[right]
                        # Independent two-point convex-envelope check.
                        at_left = left_alpha * left_reward - left_cost >= left_alpha * right_reward - right_cost
                        at_right = right_alpha * right_reward - right_cost >= right_alpha * left_reward - left_cost
                        assert at_left and at_right and right_reward >= left_reward
                        winner_pairs += 1

    # A deliberate lower-envelope selector reverses slopes and must be caught.
    bad_lines = ((F(0), F(0)), (F(1), F(1, 2)))
    fake_left, fake_right = 1, 0
    x, y = F(0), F(1)
    planted_bad_choice_rejected = not (
        x * bad_lines[fake_left][0] - bad_lines[fake_left][1]
        >= x * bad_lines[fake_right][0] - bad_lines[fake_right][1]
        and y * bad_lines[fake_right][0] - bad_lines[fake_right][1]
        >= y * bad_lines[fake_left][0] - bad_lines[fake_left][1]
    )
    passed = planted_bad_choice_rejected and winner_pairs > 0
    print("audit_method=independent upper-envelope slope ordering")
    print(f"three_action_envelopes={envelopes}")
    print(f"cross_alpha_winner_pairs={winner_pairs}")
    print(f"planted_bad_choice_rejected={str(planted_bad_choice_rejected).lower()}")
    print(f"audit_passed={str(passed).lower()}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

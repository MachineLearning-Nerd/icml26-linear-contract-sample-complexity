#!/usr/bin/env python3
"""Exact certificate for Lemma 2.1 of arXiv:2601.01496.

The proof is algebraic and universal.  The exhaustive rational instances are
regression checks of the implementation, not a substitute for that proof.
"""

from __future__ import annotations

from fractions import Fraction as F
from itertools import product

SOURCE_URL = "https://ar5iv.labs.arxiv.org/html/2601.01496"
SOURCE_SHA256 = "11409a86269459733ed9af4cee7e04d74cefd8e83f8fcba14fba54c81a18b1d9"
VARS = ("a", "ap", "R", "Rp", "c", "cp")


class Poly:
    """Tiny exact multivariate polynomial implementation for the proof identity."""

    def __init__(self, terms=None):
        self.terms = {m: F(v) for m, v in (terms or {}).items() if v}

    @classmethod
    def var(cls, name):
        powers = tuple(1 if item == name else 0 for item in VARS)
        return cls({powers: F(1)})

    def __add__(self, other):
        out = dict(self.terms)
        for monomial, value in other.terms.items():
            out[monomial] = out.get(monomial, F(0)) + value
            if not out[monomial]:
                del out[monomial]
        return Poly(out)

    def __neg__(self):
        return Poly({m: -v for m, v in self.terms.items()})

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        out = {}
        for left, lv in self.terms.items():
            for right, rv in other.terms.items():
                monomial = tuple(x + y for x, y in zip(left, right))
                out[monomial] = out.get(monomial, F(0)) + lv * rv
        return Poly(out)

    def __eq__(self, other):
        return self.terms == other.terms


def symbolic_identity_holds() -> bool:
    a, ap, reward, reward_p, cost, cost_p = map(Poly.var, VARS)
    high_optimality = ap * reward_p - cost_p - (ap * reward - cost)
    low_optimality = a * reward - cost - (a * reward_p - cost_p)
    factored = (ap - a) * (reward_p - reward)
    return high_optimality + low_optimality == factored


def best_response(rewards, costs, alpha):
    values = [alpha * reward - cost for reward, cost in zip(rewards, costs)]
    optimum = max(values)
    winners = [i for i, value in enumerate(values) if value == optimum]
    # The campaign model resolves utility ties in the principal's favor.
    return max(winners, key=lambda i: (rewards[i], -i))


def exhaustive_rational_check():
    levels = tuple(F(i, 3) for i in range(4))
    alphas = tuple(F(i, 5) for i in range(6))
    models = pairs = 0
    for action_count in range(1, 4):
        for rewards in product(levels, repeat=action_count):
            for costs in product(levels, repeat=action_count):
                models += 1
                for pos, alpha in enumerate(alphas):
                    for alpha_p in alphas[pos:]:
                        low = best_response(rewards, costs, alpha)
                        high = best_response(rewards, costs, alpha_p)
                        r_low, r_high = rewards[low], rewards[high]
                        c_low, c_high = costs[low], costs[high]
                        low_ineq = alpha * r_low - c_low >= alpha * r_high - c_high
                        high_ineq = alpha_p * r_high - c_high >= alpha_p * r_low - c_low
                        gap = (alpha_p - alpha) * (r_high - r_low)
                        assert low_ineq and high_ineq and gap >= 0
                        pairs += 1
    return models, pairs


def negative_controls():
    # If the chosen actions are not best responses, reward can decrease.
    rewards, costs = (F(0), F(1)), (F(0), F(0))
    alpha, alpha_p = F(0), F(1)
    fabricated_low, fabricated_high = 1, 0
    low_ok = alpha * rewards[fabricated_low] - costs[fabricated_low] >= alpha * rewards[fabricated_high] - costs[fabricated_high]
    high_ok = alpha_p * rewards[fabricated_high] - costs[fabricated_high] >= alpha_p * rewards[fabricated_low] - costs[fabricated_low]
    bad_monotonicity = rewards[fabricated_high] < rewards[fabricated_low]
    rejected_non_best = bad_monotonicity and not (low_ok and high_ok)

    # Reversing the parameter order invalidates the direction of the conclusion.
    descending_alpha_rejected = not (F(0) - F(1) > 0)

    # Omitting either revealed-preference inequality leaves uncancelled costs.
    a, ap, reward, reward_p, cost, cost_p = map(Poly.var, VARS)
    one_inequality = ap * reward_p - cost_p - (ap * reward - cost)
    target = (ap - a) * (reward_p - reward)
    rejected_one_sided_proof = one_inequality != target
    return rejected_non_best, descending_alpha_rejected, rejected_one_sided_proof


def main() -> int:
    identity = symbolic_identity_holds()
    models, pairs = exhaustive_rational_check()
    controls = negative_controls()
    passed = identity and all(controls)
    print("paper=arXiv:2601.01496")
    print(f"source_url={SOURCE_URL}")
    print("source_scope=Lemma 2.1 and Appendix A proof (Lemma A.1, equations 56-65)")
    print(f"source_sha256={SOURCE_SHA256}")
    print(f"symbolic_revealed_preference_identity={str(identity).lower()}")
    print(f"exact_rational_models={models}")
    print(f"ordered_alpha_pairs_checked={pairs}")
    print(f"non_best_response_control_rejected={str(controls[0]).lower()}")
    print(f"descending_alpha_control_rejected={str(controls[1]).lower()}")
    print(f"one_inequality_control_rejected={str(controls[2]).lower()}")
    print(f"all_checks_passed={str(passed).lower()}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

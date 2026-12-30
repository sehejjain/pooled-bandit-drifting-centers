"""Exact finite controls for the paired pooled-count experiment."""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import isqrt


SCALE = 10**24
GAP = F(1, 32)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def counts(n, d, gap, center, width=F(0)):
    """Integrate the count polynomial over center + width * Beta(3, 3)."""
    by_count = [[F(1)]]
    for arm in (1, -1):
        p = center + arm * gap / 2
        for _ in range((n + arm * d) // 2):
            updated = [[F(0)] * (len(by_count) + 1) for _ in range(len(by_count) + 1)]
            for k, row in enumerate(by_count):
                for power, coefficient in enumerate(row):
                    updated[k][power] += (1 - p) * coefficient
                    updated[k][power + 1] -= width * coefficient
                    updated[k + 1][power] += p * coefficient
                    updated[k + 1][power + 1] += width * coefficient
            by_count = updated
    results = tuple(
        sum(coef * F(60, (i + 3) * (i + 4) * (i + 5)) for i, coef in enumerate(row))
        for row in by_count
    )
    require(all(p > 0 for p in results) and sum(results) == 1, "invalid count law")
    return results


@cache
def pair(n, d, gap, center1, center2, width=F(0)):
    require(0 <= abs(d) <= n and (n - d) % 2 == 0, "infeasible allocation")
    first = counts(n, d, gap, center1, width)
    second = counts(n, -d, gap, center2, width)
    return {(i, j): a * b for (i, a), (j, b) in product(enumerate(first), enumerate(second))}


def risk(left, right):
    require(left.keys() == right.keys(), "support mismatch")
    return sum(min(p, right[k]) for k, p in left.items()) / 2


def affinity_interval(left, right):
    require(left.keys() == right.keys(), "support mismatch")
    low = 0
    for k, p in left.items():
        z = p * right[k]
        low += isqrt(SCALE**2 * z.numerator // z.denominator)
    return F(low, SCALE), F(low + len(left), SCALE)


def orientation_controls():
    half = F(1, 2)
    n = 4
    masked = None
    private = []
    for sign in (1, -1):
        centers = half - sign * GAP / 2, half + sign * GAP / 2
        require(abs(centers[0] - centers[1]) == GAP, "invalid mask discrepancy")
        laws = {o: pair(n, o * n, sign * GAP, *centers) for o in (1, -1)}
        if masked is None:
            masked = laws[1]
        require(masked == laws[1], "fixed orientation mask did not erase sign")
        private.append({(o, *k): p / 2 for o, law in laws.items() for k, p in law.items()})
        for o in (1, -1):
            leaked_centers = half - sign * o * GAP / 2, half + sign * o * GAP / 2
            require(pair(n, o * n, sign * GAP, *leaked_centers) == masked, "leaked mask failed")

    matched = [pair(n, n, sign * GAP, half, half) for sign in (1, -1)]
    merged = [
        {k: sum(p for (i, j), p in law.items() if i + j == k) for k in range(2 * n + 1)}
        for law in matched
    ]
    require(risk(*private) < F(1, 2), "private orientation lost sign")
    require(risk(*matched) < F(1, 2) == risk(*merged), "merging control failed")
    require(pair(n, 0, GAP, half, half) == pair(n, 0, -GAP, half, half), "balance control failed")
    return {
        "deterministic_mask_risk": str(risk(masked, masked)),
        "leaked_mask_risk": str(risk(masked, masked)),
        "matched_separate_risk": str(risk(*matched)),
        "matched_merged_risk": str(risk(*merged)),
        "private_mask_risk": str(risk(*private)),
    }


def adaptive_control(delta):
    # This prior has independent slots and satisfies the discrepancy constraint
    # pathwise because all centers belong to a single interval of width delta.
    center = (1 - delta) / 2
    terminals = ({}, {})
    budget = F(2)  # Bound on sum of d^2 / (n + n^2 * delta^2).

    def visit(path, weights, product_lower, spend, design, orientation_chance):
        n, d = design
        require(GAP**2 * d**2 <= F(n, 256), "outside small-signal range")
        local_spend = d**2 / (n + n**2 * delta**2)
        spend += local_spend
        require(spend <= budget, "path exceeded hard budget")
        terminal_paths = []
        for o, chance in ((1, orientation_chance), (-1, 1 - orientation_chance)):
            left = pair(n, o * d, GAP, center, center, delta)
            right = pair(n, o * d, -GAP, center, center, delta)
            rho_lower, _ = affinity_interval(left, right)
            step_lower = 1 - 8 * GAP**2 * local_spend
            require(0 < step_lower <= rho_lower, "finite single-step affinity bound failed")
            for (i, j), p in left.items():
                next_path = (*path, (o, i, j))
                reach = weights[0] * chance * p, weights[1] * chance * right[(i, j)]
                lower = product_lower * step_lower
                if not path and i != j:
                    next_design = (4, 2) if i > j else (7, 1)
                    next_chance = F(2, 3) if o == 1 else F(1, 4)
                    terminal_paths.extend(visit(next_path, reach, lower, spend, next_design, next_chance))
                else:
                    for law, weight in zip(terminals, reach, strict=True):
                        law[next_path] = weight
                    terminal_paths.append((spend, lower))
        return terminal_paths

    paths = visit((), (F(1), F(1)), F(1), F(0), (3, 1), F(1, 2))
    require(all(sum(law.values()) == 1 for law in terminals), "transcript mass not one")
    rho_lower, rho_upper = affinity_interval(*terminals)
    path_product = min(lower for _, lower in paths)
    require(rho_lower >= path_product >= 1 - 8 * GAP**2 * budget, "pathwise composition failed")
    require(risk(*terminals) >= rho_upper**2 / 4, "affinity-to-risk bound failed")
    return {
        "delta": str(delta),
        "max_spend": str(max(spend for spend, _ in paths)),
        "min_spend": str(min(spend for spend, _ in paths)),
        "terminal_paths": len(paths),
        "transcript_affinity_floor": str(rho_lower),
    }


def contrast_controls():
    checked = 0
    for delta in (F(0), GAP, F(1, 2)):
        for n, d in ((2, 0), (3, 1), (4, 4), (5, 3)):
            for sign, drift in product((1, -1), (delta, -delta)):
                centers = (1 + drift) / 2, (1 - drift) / 2
                outcomes = [
                    (o * (i - j), p / 2)
                    for o in (1, -1)
                    for (i, j), p in pair(n, o * d, sign * GAP, *centers).items()
                ]
                mean = sum(x * p for x, p in outcomes)
                variance = sum((x - mean)**2 * p for x, p in outcomes)
                require(mean == sign * GAP * d, "incorrect private contrast mean")
                require(variance <= F(n, 2) + n**2 * delta**2, "incorrect variance proxy")
                checked += 1
    return checked


if __name__ == "__main__":
    print(json.dumps(
        {
            "adaptive": [adaptive_control(delta) for delta in (F(0), GAP, F(1, 2))],
            "contrast_cases": contrast_controls(),
            "orientation": orientation_controls(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ))

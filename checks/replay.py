"""Deterministic rational checks for the pooled-count experiment."""
from decimal import Decimal
from fractions import Fraction as F
from functools import cache
from math import comb, isqrt, lcm
import json


@cache
def beta_weights(degree):
    denominators = [(j + 3) * (j + 4) * (j + 5) for j in range(degree + 1)]
    common = lcm(*denominators)
    return common, [60 * (common // denominator) for denominator in denominators]


@cache
def count_polynomials(n, d, theta):
    """Integer coefficients in X for outcomes with center 1/4 + X/2."""
    a = (n + d) // 2
    denominator = lcm(4, 2 * theta.denominator)
    treatment_shift = int(theta * denominator / 2)
    rows = [[1]]
    for index in range(n):
        shift = treatment_shift if index < a else -treatment_shift
        intercept = denominator // 4 + shift
        next_rows = [[0] * (index + 2) for _ in range(index + 2)]
        for count, row in enumerate(rows):
            for power, coefficient in enumerate(row):
                slope = coefficient * (denominator // 2)
                next_rows[count][power] += coefficient * (denominator - intercept)
                next_rows[count][power + 1] -= slope
                next_rows[count + 1][power] += coefficient * intercept
                next_rows[count + 1][power + 1] += slope
        rows = next_rows
    return denominator**n, rows


@cache
def count_law(n, d, theta):
    denominator, rows = count_polynomials(n, d, theta)
    common, moments = beta_weights(n)
    return tuple(F(sum(c * m for c, m in zip(row, moments)), denominator * common)
                 for row in rows)


def shared_center_law(left_design, right_design, theta):
    denominator_left, left = count_polynomials(*left_design, theta)
    denominator_right, right = count_polynomials(*right_design, theta)
    common, moments = beta_weights(len(left) + len(right) - 2)
    denominator = denominator_left * denominator_right * common
    right_integrated = [
        [sum(c * moments[i + j] for j, c in enumerate(row)) for i in range(len(left))]
        for row in right
    ]
    return tuple(
        F(sum(c * value for c, value in zip(a, b)), denominator)
        for a in left for b in right_integrated
    )


@cache
def binomial_law(n, p):
    return tuple(comb(n, j) * p**j * (1 - p)**(n - j) for j in range(n + 1))


@cache
def beta_binomial(n):
    denominator = (n + 1) * (n + 2) * (n + 3) * (n + 4) * (n + 5)
    return tuple(F(30 * (j + 1) * (j + 2) * (n - j + 1) * (n - j + 2), denominator)
                 for j in range(n + 1))


def mask_law(n, d, theta):
    """Condition on how many baseline masks land within each assignment."""
    a = (n + d) // 2
    b = n - a
    masses = [F(0)] * (n + 1)
    for base_a in range(a + 1):
        for base_b in range(b + 1):
            weight = F(comb(a, base_a) * comb(b, base_b), 2**n)
            baseline = beta_binomial(base_a + base_b)
            signal_a = binomial_law(a - base_a, F(1, 2) + theta)
            signal_b = binomial_law(b - base_b, F(1, 2) - theta)
            for i, p in enumerate(baseline):
                for j, q in enumerate(signal_a):
                    for k, r in enumerate(signal_b):
                        masses[i + j + k] += weight * p * q * r
    return tuple(masses)


def affinity_lower(plus, minus):
    scale = 10**30
    lower = 0
    for p, q in zip(plus, minus, strict=True):
        product = p * q
        lower += isqrt(product.numerator * scale**2 // product.denominator)
    return F(lower, scale)


def bayes_error(plus, minus):
    assert sum(plus) == sum(minus) == 1
    return sum(min(p, q) for p, q in zip(plus, minus, strict=True)) / 2


def adaptive_transcripts(theta):
    """Enumerate the frozen policy including its zero-cost stop branches."""
    masses = []
    path_costs = []
    path_bounds = []
    first_cost = F(1, 9)
    first_bound = 1 - 512 * theta**2 * first_cost
    continuations = {1: (4, 2), 2: (5, -1)}
    for d in (-1, 1):
        for count, probability in enumerate(count_law(3, d, theta)):
            continuation = continuations.get(count)
            if continuation is None:
                masses.append(probability / 2)
                path_costs.append(first_cost)
                path_bounds.append(first_bound)
                continue
            n, new_d = continuation
            cost = F(new_d**2, n**2)
            for conditional in count_law(n, new_d, theta):
                masses.append(probability * conditional / 2)
                path_costs.append(first_cost + cost)
                path_bounds.append(first_bound * (1 - 512 * theta**2 * cost))
    assert sum(masses) == 1
    return tuple(masses), max(path_costs), min(path_bounds)


def decimal(value):
    return format(Decimal(value.numerator) / Decimal(value.denominator), ".12f")


def main():
    law_checks = 0
    balanced_checks = 0
    max_fraction_of_bound = F(0)
    for gap in (F(1, 64), F(1, 32)):
        for n in range(1, 9):
            for d in range(-n, n + 1, 2):
                plus, minus = count_law(n, d, gap), count_law(n, d, -gap)
                assert sum(plus) == sum(minus) == 1
                assert all(p > 0 for p in plus + minus)
                assert plus == mask_law(n, d, gap) and minus == mask_law(n, d, -gap)
                law_checks += 2
                if d == 0:
                    assert plus == minus
                    balanced_checks += 1
                    continue
                coefficient = 512 * gap**2 * F(d**2, n**2)
                upper_loss = 1 - affinity_lower(plus, minus)
                assert upper_loss <= coefficient
                max_fraction_of_bound = max(max_fraction_of_bound, upper_loss / coefficient)

    gap = F(1, 32)
    adaptive_plus, cap, min_path = adaptive_transcripts(gap)
    adaptive_minus, minus_cap, minus_min_path = adaptive_transcripts(-gap)
    adaptive_affinity = affinity_lower(adaptive_plus, adaptive_minus)
    assert cap == minus_cap == F(13, 36)
    assert adaptive_affinity >= min_path == minus_min_path

    comparisons = []
    for n in (9, 17, 33):
        pooled = {}
        matched = {}
        fresh = {}
        labeled = {}
        a = (n + 1) // 2
        b = n - a
        for theta in (gap, -gap):
            pooled[theta] = count_law(n, 1, theta)
            matched[theta] = shared_center_law((n, 1), (n, -1), theta)
            fresh[theta] = tuple(
                p * q for p in pooled[theta] for q in count_law(n, -1, theta)
            )
            labeled[theta] = shared_center_law((a, a), (b, -b), theta)
            reconstructed = [F(0)] * (n + 1)
            for i in range(a + 1):
                for j in range(b + 1):
                    reconstructed[i + j] += labeled[theta][i * (b + 1) + j]
            assert tuple(reconstructed) == pooled[theta]
        risks = {
            name: bayes_error(laws[gap], laws[-gap])
            for name, laws in (
                ("two_releases_shared_center", matched),
                ("two_releases_independent_centers", fresh),
                ("single_pooled_release", pooled),
                ("single_release_labeled_totals", labeled),
            )
        }
        assert risks["two_releases_shared_center"] < risks["two_releases_independent_centers"]
        assert risks["single_release_labeled_totals"] < risks["single_pooled_release"]
        comparisons.append({
            "each_batch_size": n,
            "exact_bayes_risk": {name: str(risk) for name, risk in risks.items()},
            "rounded_bayes_risk": {name: decimal(risk) for name, risk in risks.items()},
        })

    print(json.dumps({
        "exact_count_laws_checked": law_checks,
        "balanced_swap_pairs_checked": balanced_checks,
        "maximum_certified_affinity_loss_over_bound": decimal(max_fraction_of_bound),
        "adaptive_transcript": {
            "atomic_history_count": len(adaptive_plus),
            "pathwise_budget": str(cap),
            "minimum_path_product_bound": str(min_path),
            "certified_affinity_lower": str(adaptive_affinity),
            "exact_bayes_risk": str(bayes_error(adaptive_plus, adaptive_minus)),
        },
        "matched_and_labeled_controls": comparisons,
        "gate": "PASS",
    }, indent=2))


if __name__ == "__main__":
    main()

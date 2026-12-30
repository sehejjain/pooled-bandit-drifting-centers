"""Exact arithmetic spot checks and finite polynomial certificates."""

from fractions import Fraction as F
import json
from math import comb, factorial, prod


def require(condition, reason):
    if not condition:
        raise ArithmeticError(reason)


def variation():
    # Both sides are polynomials of degree at most four, so five evaluations suffice.
    coefficients = (13440, 15037, 5373, 707, 3)
    for k in range(5):
        difference = 16 * prod(range(k + 2, k + 6)) - 30 * (k + 1) * (
            F(25, 48) * k * (k * k - 1) + 4 * (k + 1) * (k + 2))
        require(8 * difference == sum(c * k**i for i, c in enumerate(coefficients)),
                "variation certificate mismatch")
    require(min(coefficients) > 0, "negative coefficient")
    return coefficients


def second_difference():
    checked = 0
    for k in range(65):
        n = k + 2
        norm = 0
        for x in range(n + 1):
            a, b, c = [comb(k, y) if 0 <= y <= k else 0 for y in (x, x - 1, x - 2)]
            derivative = F(a - 2 * b + c, 2**k)
            formula = F(comb(n, x), 2**n) * F(4 * ((2 * x - n)**2 - n), n * (n - 1))
            require(derivative == formula, "second difference identity")
            norm += abs(derivative)
            checked += 1
        require(norm <= F(8, k + 1), "binomial smoothing norm")
    return checked


def finite_separation():
    delta = F(1, 32)
    n = 2**36
    heights = [F(1, 2**p) for p in (8, 11, 14)]
    magnitudes = []
    for h in heights:
        d = n * (1 - h / delta)
        require(d.denominator == 1 and d % 2 == 0 and 0 < d <= n, "grid")
        require(h <= delta / 6 and n * h**2 / 16 >= 16, "noise margin")
        require(-3 * h / 2 < -h - h / 4 < -h / 2 + h / 4 < 0, "reversal")
        require(min(delta - h, 2 * h) - h / 4 > 3 * h / 2, "ordinary decision")
        magnitudes.append(int(d))
    require(all(a / 2 > 3 * b for a, b in zip(heights, heights[1:])), "ambiguity")
    # Positive Taylor terms lower-bound exp(16) without floating point.
    exp_floor = sum(F(16**i, factorial(i)) for i in range(17))
    upper = F(1, 2 * len(heights)) + 2 / exp_floor
    lower = (1 - 32 * delta**2) / 4
    require(upper < F(167, 1000) < lower == F(31, 128), "separation")
    return {"n": n, "magnitudes": magnitudes, "random_upper": str(upper),
            "prescribed_lower": str(lower)}


if __name__ == "__main__":
    print(json.dumps({"variation_coefficients_times_eight": variation(),
                      "second_difference_entries": second_difference(),
                      "separation": finite_separation()}, sort_keys=True))

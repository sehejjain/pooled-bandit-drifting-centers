"""Rational interval checks for a randomized imbalance magnitude."""

import json
from fractions import Fraction as F
from itertools import product
from math import comb


DELTA = F(1, 32)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def scales(n, cutoff):
    h = DELTA / 8
    result = []
    while h >= cutoff:
        d = n * (1 - h / DELTA)
        require(d.denominator == 1 and 0 < d < n and (n - d) % 2 == 0, "infeasible d")
        result.append(h)
        h /= 16
    return result


def certify(h, k_start, k_end):
    """Check endpoints of all linear observation intervals on a clean region."""
    threshold = 3 * h / 2
    noise = h / 4
    for sign in (1, -1):
        for aligned in (True, False):
            means = [
                sign * (2 * DELTA - h - k if aligned else k - h)
                for k in (k_start, k_end)
            ]
            low = min(means) - noise
            high = max(means) + noise
            expected_regions = (
                ((None, -threshold), (0, threshold))
                if sign == -1
                else ((-threshold, 0), (threshold, None))
            )
            require(
                any((lo is None or lo < low) and (hi is None or high < hi)
                    for lo, hi in expected_regions),
                "observation envelope crosses a decision boundary",
            )


def experiment(q):
    n = 2**(4 * q)
    selected = scales(n, F(1, 2**q))
    ambiguous = sorted((h / 2, 3 * h) for h in selected)
    require(len(selected) == (q - 8) // 4 + 1, "incorrect number of scales")
    require(all(end < start for (_, end), (start, _) in zip(ambiguous, ambiguous[1:])),
            "overlapping ambiguity intervals")
    for h in selected:
        require(0 < h / 2 < 3 * h < DELTA, "ambiguity interval outside allowed range")
        certify(h, 0, h / 2)
        certify(h, 3 * h, DELTA)
        # At k=0 and adverse orientation, the sign-only rule fails on
        # the whole small-noise event under either sign.
        require(-h + h / 4 < 0 < h - h / 4, "sign-only control failed")

    # Hoeffding gives 2 exp(-n h^2/16). Bound it rationally using
    # e^x >= 1 + x + x^2/2. Smallest h gives the largest tail.
    x = n * min(selected)**2 / 16
    tail = 2 / (1 + x + x**2 / 2)
    return {
        "log2_n": 4 * q,
        "max_ambiguous_scales": 1,
        "scales": len(selected),
        "sign_only_risk_lower": str((1 - tail) / 2),
        "test_risk_upper": str(min(1, F(1, len(selected)) + tail)),
    }


def fixed_magnitude_control(n):
    """Integrate the two-point drift prior for full imbalance."""
    def mass(p, count):
        return comb(n, count) * p**count * (1 - p)**(n - count)

    laws = []
    for sign in (1, -1):
        law = {}
        for orientation in (1, -1):
            for i, j in product(range(n + 1), repeat=2):
                p = F(1, 2) + sign * orientation * DELTA
                law[orientation, i, j] = (
                    mass(F(1, 2), i) * mass(F(1, 2), j) + mass(p, i) * mass(1 - p, j)
                ) / 4
        require(sum(law.values()) == 1, "fixed-magnitude law is not normalized")
        laws.append(law)
    risk = sum(min(p, laws[1][key]) for key, p in laws[0].items()) / 2
    require(F(1, 4) <= risk < F(1, 2), "fixed-magnitude risk bound failed")
    return {"n": n, "risk": str(risk)}


if __name__ == "__main__":
    print(json.dumps(
        {
            "multiscale": [experiment(q) for q in (8, 12, 20, 36, 68)],
            "fixed_full_magnitude": [fixed_magnitude_control(n) for n in (1, 4, 16)],
        },
        sort_keys=True, separators=(",", ":"),
    ))

"""Deterministic exact checks of the two-release Bernoulli count model."""

import json
from fractions import Fraction as F
from functools import cache
from math import comb, isqrt


HALF = F(1, 2)
SCALE = 10**30


def require(condition, label):
    if not condition:
        raise ValueError(label)


def convolve(left, right):
    coefficients = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            coefficients[i + j] += a * b
    return coefficients


@cache
def beta_moment(power):
    return F(60, (power + 3) * (power + 4) * (power + 5))


def direct(n, d, gap, drift, *, center_offset=F(0)):
    """Expand the outcome generating function in the count and latent X."""
    # All trial probabilities have denominator D and numerator a+b*X.
    D = 2 * gap.denominator * drift.denominator * center_offset.denominator
    slope = int(D * drift)
    rows = [[1]]
    for i in range(n):
        signal = gap if i < (n + d) // 2 else -gap
        intercept = int(D * (HALF + center_offset + (signal - drift) / 2))
        updated = [[0] * (i + 2) for _ in range(i + 2)]
        for y, row in enumerate(rows):
            for power, coefficient in enumerate(row):
                updated[y][power] += (D - intercept) * coefficient
                updated[y][power + 1] -= slope * coefficient
                updated[y + 1][power] += intercept * coefficient
                updated[y + 1][power + 1] += slope * coefficient
        rows = updated
    return [sum(a * beta_moment(k) for k, a in enumerate(row)) / D**n for row in rows]


@cache
def binomial_integers(n, numerator, denominator):
    return tuple(comb(n, k) * numerator**k * (denominator - numerator)**(n - k)
                 for k in range(n + 1))


def binomial(n, p):
    return tuple(F(value, p.denominator**n)
                 for value in binomial_integers(n, p.numerator, p.denominator))


@cache
def beta_binomial(k):
    return tuple(F(comb(x + 2, 2) * comb(k - x + 2, 2), comb(k + 5, 5))
                 for x in range(k + 1))


def masked(n, d, gap, drift, *, scale_signal=True, mask_probability=None):
    """Sum over the counts of selected baseline masks in each arm."""
    u = HALF + gap / (2 * (1 - drift if scale_signal else 1))
    probability = drift if mask_probability is None else mask_probability
    da, db = (n + d) // 2, (n - d) // 2
    result = [F(0)] * (n + 1)
    for ka, wa in enumerate(binomial(da, probability)):
        if not wa:
            continue
        for kb, wb in enumerate(binomial(db, probability)):
            if not wb:
                continue
            a, b = da - ka, db - kb
            signal = convolve(binomial_integers(a, u.numerator, u.denominator),
                              binomial_integers(b, u.denominator - u.numerator, u.denominator))
            k = ka + kb
            # All entries of the beta-binomial share this denominator.
            baseline = [comb(x + 2, 2) * comb(k - x + 2, 2) for x in range(k + 1)]
            weight = wa * wb / (comb(k + 5, 5) * u.denominator**(a + b))
            for y, coefficient in enumerate(convolve(baseline, signal)):
                result[y] += weight * coefficient
    return result


def validate(n, r, drift, gap):
    require(n > 0 and 0 <= r <= n and (n - r) % 2 == 0, "infeasible allocation")
    require(0 <= drift <= HALF, "inadmissible drift")
    require(0 < gap <= F(1, 32) and (16 * gap * r)**2 <= n, "outside signal scope")


def affinity_interval(p, q):
    if p == q:
        return F(1), F(1)
    lower = upper = 0
    for a, b in zip(p, q, strict=True):
        product = a * b
        scaled = product.numerator * SCALE**2
        root = isqrt(scaled // product.denominator)
        lower += root
        upper += root + (root**2 * product.denominator != scaled)
    return F(lower, SCALE), min(F(upper, SCALE), F(1))


def revealed_bounds(n, r, drift, gap, full_loss_interval):
    """Reveal aligned masks and matched signal bits. Certify the residual laws."""
    u = HALF + gap / (2 * (1 - drift))
    range_width = 2 * u - 1
    lower = upper = 0
    joint_weights_by_k = [F(0)] * (n + 1)
    matched = binomial(n - r, drift)
    for j, weight_j in enumerate(binomial(r, 1 - drift)):
        if not weight_j:
            continue
        for l, weight_l in enumerate(matched):
            if not weight_l:
                continue
            k = r - j + l
            weight = weight_j * weight_l
            joint_weights_by_k[k] += weight
            p = convolve(beta_binomial(k), binomial(j, u))
            q = convolve(beta_binomial(k), binomial(j, 1 - u))
            lo, hi = affinity_interval(p, q)
            require(1 - lo <= 16 * range_width**2 * j**2 / (k + 1)**2,
                    "conditional loss bound")
            lower += weight * (1 - hi)
            upper += weight * (1 - lo)
    k_law = binomial(n, drift)
    require(joint_weights_by_k == list(k_law), "wrong marginal mask law")
    inverse_moment = sum(weight / (k + 1)**2 for k, weight in enumerate(k_law))
    require(full_loss_interval[1] <= lower, "revealing masks decreased loss")
    require(upper <= 16 * range_width**2 * r**2 * inverse_moment, "averaged loss bound")
    if drift:
        require(inverse_moment <= 2 / ((n + 1) * (n + 2) * drift**2), "inverse moment bound")


def bayes_error(p, q, orientations):
    """Exact equal-prior testing error, with separate observations for each slot."""
    plus, minus = [F(1)], [F(1)]
    for orientation in orientations:
        a, b = (p, q) if orientation == 1 else (q, p)
        plus = [x * y for x in plus for y in a]
        minus = [x * y for x in minus for y in b]
    return sum(min(a, b) for a, b in zip(plus, minus, strict=True)) / 2


def expected_contrast(n, r, gap, first_center, second_center, orientation):
    d = r * orientation
    return orientation * (n * first_center + gap * d / 2
                          - n * second_center + gap * d / 2)


def run_case(n, r, drift, gap):
    validate(n, r, drift, gap)
    # Flipping the gap or the allocation orientation has the same law.
    p, q = (direct(n, r, sign * gap, drift) for sign in (1, -1))
    for sign, pmf in ((1, p), (-1, q)):
        require(sum(pmf) == 1 and min(pmf) > 0, "invalid count law")
        require(pmf == masked(n, r, sign * gap, drift), "mask identity")
        require(pmf == direct(n, sign * r, gap, drift), "orientation identity")
        require(sum(k * mass for k, mass in enumerate(pmf)) == (n + sign * gap * r) / 2,
                "count mean")
    require(p == q[::-1] and ((p == q) == (r == 0)), "count reflection or balance")

    lo, hi = affinity_interval(p, q)
    if drift and r:
        revealed_bounds(n, r, drift, gap, (1 - hi, 1 - lo))
        require(1 - lo <= 128 * gap**2 * r**2 / ((n + 1) * (n + 2) * drift**2),
                "beta-drift loss bound")
    constant_plus, constant_minus = (direct(n, r, sign * gap, F(0)) for sign in (1, -1))
    constant_lo, _ = affinity_interval(constant_plus, constant_minus)
    require(1 - constant_lo <= 16 * gap**2 * r**2 / n, "constant-center loss bound")
    require(1 - lo <= 64 * gap**2 * r**2 / n, "beta-drift fair-mask loss bound")

    error = bayes_error(p, q, (1, -1))
    require(error == bayes_error(p, q, (-1, 1)), "orientation changed testing error")
    require(lo**4 / 4 <= error <= hi**2 / 2, "pair testing bounds")
    if r:
        require(error < HALF, "separate counts should distinguish signs")
    else:
        require(error == HALF, "balanced allocation revealed sign")

    require(1 - lo <= 256 * gap**2 * r**2 / (n + n**2 * drift**2),
            "same-prior interpolated loss bound")
    for contrast_drift in (-drift, drift):
        centers = (HALF + contrast_drift / 2, HALF - contrast_drift / 2)
        contrasts = [expected_contrast(n, r, gap, *centers, s) for s in (1, -1)]
        require(sum(contrasts) / 2 == gap * r, "private-orientation mean")
        require(sum((value - gap * r)**2 for value in contrasts) / 2 <= n**2 * drift**2,
                "orientation variance bound")
    return {"n": n, "r": r, "delta": str(drift), "gap": str(gap),
            "beta_drift_pair_error": format(float(error), ".10f")}


def check_controls():
    n, r, drift, gap = 5, 3, HALF, F(1, 32)
    actual = direct(n, r, gap, drift)
    require(actual != masked(n, r, gap, drift, scale_signal=False), "wrong signal scaling passed")
    require(actual != masked(n, r, gap, drift, mask_probability=drift**2), "wrong mask weight passed")
    # If the center assignment can see the orientation, it can reverse the contrast.
    for s in (1, -1):
        centers = HALF - s * drift / 2, HALF + s * drift / 2
        require(expected_contrast(n, r, gap, *centers, s) < 0, "orientation leakage control")
    invalid = [(3, 0, F(0), gap), (2, 3, F(0), gap), (0, 0, F(0), gap),
               (4, 2, F(3, 4), gap), (4, 2, F(-1, 8), gap),
               (4, 2, F(0), F(0)), (4, 2, F(0), F(1, 16)), (16, 16, F(0), gap)]
    for args in invalid:
        try:
            validate(*args)
        except ValueError:
            continue
        raise ValueError(f"out-of-scope design passed: {args}")
    return len(invalid) + 3


def check_pair_composition():
    p, q = (direct(3, 1, sign * F(1, 32), HALF) for sign in (1, -1))
    lo, hi = affinity_interval(p, q)
    pair = bayes_error(p, q, (1, -1))
    repeated = bayes_error(p, q, (1, -1, 1, -1))
    alternate = bayes_error(p, q, (-1, 1, 1, -1))
    require(lo**8 / 4 <= repeated <= hi**4 / 2, "two-pair testing bounds")
    require(repeated == alternate and repeated < pair < HALF, "two-pair composition")
    # Sum the likelihoods by the released grand total to verify loss of sign
    # information under this prior when the two releases are merged.
    merged = [[F(0)] * 7 for _ in (1, -1)]
    for a in range(4):
        for b in range(4):
            merged[0][a + b] += p[a] * q[b]
            merged[1][a + b] += q[a] * p[b]
    require(merged[0] == merged[1] and sum(merged[0]) == 1, "merged-count control")


def check_shifted_centers():
    gap = F(1, 32)
    distances = []
    for n, r in ((3, 1), (5, 3), (16, 2), (4, 0), (4, 4)):
        shift = gap * r / n
        p, q = (direct(n, r, sign * gap, F(0), center_offset=-sign * shift / 2)
                for sign in (1, -1))
        require(p == q[::-1], "shifted-center sign reflection")
        for pmf in (p, q):
            require(sum(y * a for y, a in enumerate(pmf)) == F(n, 2), "shifted-center mean")
        require(sum(y**2 * (a - b) for y, (a, b) in enumerate(zip(p, q, strict=True))) == 0,
                "shifted-center variance")
        tv = sum(abs(a - b) for a, b in zip(p, q, strict=True)) / 2
        if 0 < r < n:
            require(0 < tv <= gap**3, "shifted-center heterogeneous control")
        else:
            require(tv == 0, "shifted-center balanced or pure control")
        distances.append({"n": n, "r": r, "tv": format(float(tv), ".6g")})
    return distances


def main():
    probes = [(1, 1, F(0), F(1, 32)), (2, 0, HALF, F(1, 32)),
              (5, 3, HALF, F(1, 32)), (7, 1, F(1, 4096), F(1, 32)),
              (16, 16, HALF, F(1, 64)), (16, 2, F(1, 4), F(1, 32)),
              (17, 3, F(1, 4), F(1, 32)), (15, 3, F(1, 4), F(1, 32)),
              (64, 16, F(1, 8), F(1, 32)), (81, 3, HALF, F(1, 32)),
              (128, 4, F(0), F(1, 32))]
    cases = [run_case(*probe) for probe in probes]
    check_pair_composition()
    print(json.dumps({"status": "pass", "negative_controls": check_controls(), "cases": cases,
                      "shifted_center_controls": check_shifted_centers()},
                     separators=(",", ":")))


if __name__ == "__main__":
    main()

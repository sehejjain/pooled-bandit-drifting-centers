"""Exact finite controls for the two-magnitude separation."""

import json
from fractions import Fraction as F
from math import comb, isqrt


HALF = F(1, 2)
POSITIVE = (-HALF, F(3, 2))
NEGATIVE = (-F(3, 2), HALF)
SCALE = 10**24


def require(condition, label):
    if not condition:
        raise ValueError(label)


def binomial(n, p):
    return tuple(comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1))


def pooled(n, d, center, signed_gap):
    require(abs(d) <= n and (n - d) % 2 == 0, "infeasible allocation")
    require(F(1, 4) <= center <= F(3, 4), "inadmissible center")
    a = (n + d) // 2
    result = [F(0)] * (n + 1)
    for i, x in enumerate(binomial(a, center + signed_gap / 2)):
        for j, y in enumerate(binomial(n - a, center - signed_gap / 2)):
            result[i + j] += x * y
    return tuple(result)


def sign_probability(z):
    if z == 0:
        return HALF
    return F(int(z > 0))


def distances(z):
    return tuple(min(abs(z - value) for value in points) for points in (POSITIVE, NEGATIVE))


def soft_probability(z):
    positive, negative = distances(z)
    denominator = positive**2 + negative**2
    require(denominator >= HALF, "distance denominator below 1/2")
    return negative**2 / denominator


def exp_negative_upper(x):
    """Upper-bound exp(-x) by the reciprocal of a Taylor lower bound on exp(x)."""
    require(x >= 0, "negative exponent magnitude")
    partial = term = F(1)
    for k in range(1, 17):
        term *= x / k
        partial += term
    return 1 / partial


def sqrt_upper(x):
    scaled = x.numerator * SCALE**2
    root = isqrt(scaled // x.denominator)
    return F(root + (root**2 * x.denominator < scaled), SCALE)


def check_full(n, r, gap, delta, u, sign, orientation, first, second):
    # The variables in signed-contrast order have parameters p >= q.
    contrast_sign = sign * orientation
    exact = (first, second) if contrast_sign == 1 else (second, first)
    p, q = tuple(sum(k * v for k, v in enumerate(law)) / n for law in exact)
    require(p - q == delta + contrast_sign * u >= 0, "full-cap signed mean")
    a, b = binomial(n, p), binomial(n, q)
    error = sum(pa * qb * (1 - sign_probability(i - j)) for i, pa in enumerate(a)
                for j, qb in enumerate(b))
    exact_error = sum(pa * qb * (1 - sign_probability(i - j)) for i, pa in enumerate(exact[0])
                      for j, qb in enumerate(exact[1]))
    overlap = sum(min(pa * qb, a[j] * b[i]) for i, pa in enumerate(a) for j, qb in enumerate(b))
    require(2 * error == overlap, "fair-tie sign rule failed to attain half the swapped overlap")
    if p == q:
        require(error == HALF, "equal parameters should give fair error")
    affinity_upper = sqrt_upper(p * q) + sqrt_upper((1 - p) * (1 - q))
    require(2 * error <= affinity_upper**(2 * n), "affinity upper bound failed")
    difference_squared = (p - q)**2
    # Certify rho_B^2 <= 1-(p-q)^2 by isolating its nonnegative radical.
    left = 1 - difference_squared - p * q - (1 - p) * (1 - q)
    require(left >= 0 and left**2 >= 4 * p * q * (1 - p) * (1 - q), "one-bit affinity inequality")
    require(2 * error <= (1 - difference_squared)**n <= exp_negative_upper(n * difference_squared),
            "binomial proxy exponential envelope")
    if r == n:
        require(exact == (a, b) and exact_error == error, "pure allocation differs from its binomial law")
    else:
        for actual, proxy in zip(exact, (a, b), strict=True):
            tv = sum(abs(x - y) for x, y in zip(actual, proxy, strict=True)) / 2
            require(0 < tv <= 8 * gap**2, "single-slot total variation bound")
        tv = sum(abs(x * y - a[i] * b[j]) for i, x in enumerate(exact[0])
                 for j, y in enumerate(exact[1])) / 2
        require(abs(exact_error - error) <= tv <= 16 * gap**2, "pair proxy total variation bound")
    return exact_error


def check_half(n, delta, u, sign, orientation, first, second):
    distribution = [(F(orientation * (i - j), n) / delta, a * b)
                    for i, a in enumerate(first) for j, b in enumerate(second)]
    mean = sum(z * mass for z, mass in distribution)
    k = 1 - abs(u) / delta
    correct_set = POSITIVE if sign == 1 else NEGATIVE
    distance = min(abs(mean - point) for point in correct_set)
    variance = sum((z - mean)**2 * mass for z, mass in distribution)
    msd = sum(min((z - point)**2 for point in correct_set) * mass for z, mass in distribution)
    N = n * delta**2
    require(mean == F(sign, 2) + orientation * u / delta, "half-imbalance mean")
    require(distance <= k and variance <= 1 / (2 * N), "half-imbalance geometry or variance")
    require(msd <= variance + distance**2, "distance moment")
    error = F(0)
    for z, mass in distribution:
        decision = soft_probability(z)
        require(decision + soft_probability(-z) == 1, "soft decision did not flip with sign")
        error += mass * ((1 - decision) if sign == 1 else decision)
    require(error <= min(1, 2 * msd) <= min(1, 2 * k**2 + 1 / N), "half-imbalance error envelope")
    return error


def small_cases():
    output = []
    designs = [(4, 4, F(1, 32), HALF),
               (8, 8, F(1, 64), F(1, 4) + F(1, 128)),
               (12, 12, F(1, 32), F(3, 4) - F(1, 64)),
               (6, 4, F(1, 32), HALF),
               (8, 4, F(1, 32), F(1, 4) + F(1, 128)),
               (12, 8, F(1, 64), F(3, 4) - F(1, 192))]
    for n, r, gap, midpoint in designs:
        delta = gap * r / n
        replacement = F(0) if r == n else F(4, 5) * 16 * gap**2
        maximum = F(0)
        count = 0
        for relative in (-F(1), -F(2, 3), -F(1, 8), F(0), F(1, 8), F(2, 3), F(1)):
            u = relative * delta
            for sign in (-1, 1):
                full_error = half_error = F(0)
                for orientation in (-1, 1):
                    for d in (r, r // 2):
                        first = pooled(n, orientation * d, midpoint + u / 2, sign * gap)
                        second = pooled(n, -orientation * d, midpoint - u / 2, sign * gap)
                        require(sum(first) == sum(second) == 1, "invalid pooled laws")
                        if d == r:
                            full_error += check_full(n, r, gap, delta, u, sign, orientation, first, second) / 2
                        else:
                            half_error += check_half(n, delta, u, sign, orientation, first, second) / 2
                        count += 1
                N = n * delta**2
                x = N * (1 - abs(relative))**2
                error = (4 * full_error + half_error) / 5
                conservative = (exp_negative_upper(x) + exp_negative_upper(N) + min(1, (2 * x + 1) / N)) / 5
                require(error <= conservative + replacement, "combined error envelope")
                maximum = max(maximum, error)
        output.append({"n": n, "r": r, "gap": str(gap), "delta": str(delta),
                       "midpoint": str(midpoint), "conditional_laws": count,
                       "maximum_mixture_error": format(float(maximum), ".8f")})
    return output


def tail_controls():
    output = []
    gap = F(1, 32)
    for n, r, cutoff in ((5120, 5120, F(31, 128)), (8192, 8192, F(113, 500)),
                         (32768, 16384, F(119, 500))):
        delta = gap * r / n
        N = n * delta**2
        kink = (N - 1) / 2
        require(n % 2 == 0 and r % 4 == 0 and 0 < kink < N, "infeasible split or envelope kink")
        # On [0,kink] the exponential plus affine piece is convex. Past
        # the kink the capped piece is constant and the exponential falls.
        # Both endpoint upper bounds decrease as N increases.
        bound = (1 + exp_negative_upper(N) + max(1 / N, exp_negative_upper(kink))) / 5
        if r < n:
            replacement = F(4, 5) * 16 * gap**2
            require(replacement == F(1, 80) and cutoff < F(31, 128), "interior separation constants")
            bound += replacement
        require(bound < cutoff, "uniform tail cutoff failed")
        output.append({"n": n, "r": r, "N": int(N), "upper_bound": format(float(bound), ".10f"),
                       "cutoff": str(cutoff)})
    return output


def controls():
    for z in POSITIVE:
        require(soft_probability(z) == 1, "positive set rejected")
    for z in NEGATIVE:
        require(soft_probability(z) == 0, "negative set rejected")
    require(soft_probability(F(0)) == sign_probability(F(0)) == HALF, "fair tie failed")
    require(distances(F(0)) == (HALF, HALF), "wrong distance benchmark")
    # Wrong squared-distance numerator reverses all decisions on the supports.
    require(1 - soft_probability(POSITIVE[0]) == 0, "swapped numerator control")
    # Choosing minus on ties makes the positive-sign error larger at p=q.
    a = binomial(4, HALF)
    tie_mass = sum(p**2 for p in a)
    require((1 - tie_mass) / 2 + tie_mass > HALF, "unfair tie control")
    # Dropping the adverse orientation hides a half-error at endpoint drift.
    favored = sum(x * y * (1 - sign_probability(i - j))
                  for i, x in enumerate(binomial(4, F(17, 32)))
                  for j, y in enumerate(binomial(4, F(15, 32))))
    require(favored < (favored + HALF) / 2, "omitting adverse orientation control")
    return 3


def main():
    print(json.dumps({"status": "pass", "small_cases": small_cases(), "uniform_tails": tail_controls(),
                      "negative_controls": controls()}, separators=(",", ":")))


if __name__ == "__main__":
    main()

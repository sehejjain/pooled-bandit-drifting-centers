"""Rational controls for the unknown-gap two-stage rule."""

import json
from collections import defaultdict
from fractions import Fraction as F


GAP_CAP = F(1, 32)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def log_interval(x):
    """Enclose log(x) by the positive atanh series, for rational x >= 1."""
    z = (x - 1) / (x + 1)
    terms = 64
    partial = 2 * sum(z ** (2 * i + 1) / (2 * i + 1) for i in range(terms))
    remainder = 2 * z ** (2 * terms + 1) / ((2 * terms + 1) * (1 - z**2))
    return partial, partial + remainder


def threshold_controls():
    cases = 0
    for budget in (2, 3, 4, 5, 17, 64):
        first = budget // 2
        fallback = budget - first
        require(3 * first >= budget and 2 * fallback >= budget, "split too short")
        for relative_gap in (F(0), F(1), F(199, 100), F(2), F(201, 100), F(8)):
            # In units of tau, the exponent target B(v+L) is B(g^2/tau^2+1).
            v_over_l = relative_gap**2
            target = budget * (v_over_l + 1)
            wrong_confident = first * (relative_gap + 1)**2
            require(3 * wrong_confident >= target, "wrong-confident exponent too small")
            if relative_gap >= 2:
                require(relative_gap - 1 >= relative_gap / 2, "fallback margin lost")
                require(15 * first * v_over_l / 4 >= target, "fallback tail too weak")
            else:
                require(10 * fallback > target, "reversal exponent too small")
            for sign in (-1, 1):
                for average in (-F(101, 100), -F(1), -F(99, 100), F(99, 100), F(1), F(101, 100)):
                    if abs(average) >= 1 and sign * average < 0:
                        require(relative_gap - sign * average >= relative_gap + 1,
                                "wrong confidence escaped its tail")
                    if abs(average) < 1 and relative_gap >= 2:
                        require(relative_gap - sign * average > relative_gap / 2,
                                "fallback escaped its tail")
            cases += 1
    return cases


def crossing_controls():
    cases = 0
    for power in (16, 32, 128):
        m_star = power + 1
        # In sigma units, delta=2^power. Since sqrt(1+log M*)<=M*,
        # lambda(a0)<=1+M*, so M(a0) is at least 1+floor(power/2).
        require(1 + m_star <= 2 ** (power // 2), "nominal scale loses too many targets")
        require((1 + power // 2)**2 >= m_star, "log scale counts not comparable")
        for budget in (2, 3, 4, 17):
            first = budget // 2
            holdout = budget - first
            for g in (-F(1), -F(99, 100), F(0), F(399, 100), F(4), F(401, 100), F(16)):
                require(g + 2 >= 1, "wrong-confidence margin below tau")
                if g < 4:
                    v_over_l = max(0, g)**2
                    require(v_over_l < 16 and 2 * holdout >= budget, "holdout range failed")
                    require(51 * first * (g + 2)**2 >= budget * (v_over_l + 1),
                            "crossing wrong-confidence exponent too small")
                else:
                    require(g - 2 >= g / 2, "crossing fallback margin too small")
                    require(3 * first * (g + 2)**2 >= budget * (g**2 + 1),
                            "crossing wrong-confidence exponent too small at large gap")
                    require(13 * first * g**2 / 4 >= budget * (g**2 + 1),
                            "crossing fallback exponent too small")
                cases += 1
    return cases


def strip_controls():
    cases = 0
    for side in (2**12, 2**20, 2**36):
        n = side**2
        sigma = F(1, side)
        delta = F(1, 64)
        m_index = (side // 64).bit_length()
        low, high = log_interval(F(m_index))
        low += 1
        high += 1
        require(0 < low <= high, "invalid log enclosure")
        require(delta + high * sigma <= GAP_CAP, "second gap exceeds model cap")
        require((high + 1) * sigma < delta, "prior strips intersect")
        for scaled in (F(0), low / 2, high, 2 * high):
            d = n - 2 * int(n * scaled * sigma / (2 * delta))
            h = delta * (1 - F(d, n))
            require(0 <= d <= n and (n - d) % 2 == 0, "strip action off grid")
            if h < low * sigma:
                # At D0, U=-s(m-x), U'=s(m-x); |U| is delta-h-x.
                m = delta * d / n
                for x in (F(0), sigma):
                    for orientation in (-1, 1):
                        u = -orientation * (m - x)
                        require(delta - (low + 1) * sigma <= abs(u) <= delta,
                                "matched points outside prior strips")
                        require(abs(orientation * m + u) == x, "wrong strip residual")
                cases += 1
            if h >= high * sigma:
                require((delta + high * sigma) * d / n <= delta, "second-gap match failed")
                cases += 1
    return cases


def sharp_prior_controls():
    """Use sigma units so the strip geometry needs no giant integer sizes."""
    counts = {"continuous": 0, "endpoint": 0}
    for t in (F(1), F(5, 4), F(4), F(16), F(2**16)):
        delta = 4 * t
        for h in (F(0), F(49, 100), F(1, 2), t / 2, 99 * t / 100):
            require(0 <= h < t, "sharp prior received an out-of-band gap")
            m = delta - h
            if h < F(1, 2):
                # Match opposite atoms at ±delta, giving z=h<sigma/2.
                require((m - delta)**2 < F(1, 4), "sharp atom residual too large")
                counts["endpoint"] += 1
                continue
            for orientation in (-1, 1):
                for x in (-h / 2, h / 2):
                    u = -orientation * m + x
                    other = orientation * m + x
                    require(orientation * m + (u - other) / 2 == 0,
                            "sharp strip means did not align")
                    for point in (u, other):
                        depth = delta - abs(point)
                        require(h / 2 <= depth <= 3 * h / 2 < 2 * t,
                                "sharp strip matching escaped the support")
                        require(1 + depth <= 7 * h / 2,
                                "sharp strip density denominator too large")
            counts["continuous"] += 1
    return counts


def sharp_scale_controls():
    """Use L=16^k and normalize lengths by sigma."""
    scale_counts = []
    stress_cases = 0
    for k in (1, 4, 8, 16, 32, 64):
        quarter_power = 2**k
        sqrt_l = quarter_power**2
        delta = 32 * sqrt_l
        side = 2048 * sqrt_l + 1
        n = side**2
        r = n - 2
        require(F(delta, side) * n / r <= GAP_CAP, "nominal gap above model cap")
        target = quarter_power
        count = 0
        while target <= sqrt_l:
            steps = (F(delta - target, delta) * r - 1) // 2
            d = 1 + 2 * steps
            rounded = delta - F(delta * d, r)
            require(0 < d <= r and (n - d) % 2 == 0, "sharp rounded action infeasible")
            require(target <= rounded < target + F(2 * delta, r) <= F(17, 16) * target,
                    "sharp grid rounding outside its envelope")
            # Check both limits of the rounded distance envelope.
            for h in (F(target), F(17, 16) * target):
                require(h <= 2 * sqrt_l and h <= delta / 6, "sharp rounded distance exceeds cap")
                require(F(59, 44) * h < 3 * h / 2, "sharp reversal margin failed")
                for g in (16 * sqrt_l, 32 * sqrt_l, 256 * sqrt_l):
                    w = 1 + F(g, delta)
                    adverse = g - h * w
                    require(adverse > 3 * h / 2 + F(g, 4), "sharp confident sign margin failed")
                    require(g**2 + sqrt_l**2 <= F(257, 256) * g**2,
                            "large-gap target not dominated by v")
                    stress_cases += 1
            require(16 * target > 6 * F(17, 16) * target, "sharp scale intervals overlap")
            count += 1
            target *= 16
        require(count == 1 + k // 4, "sharp scale count disagrees with dyadic formula")
        scale_counts.append(count)
    return {"counts": scale_counts, "large_gap_margins": stress_cases}


def binomial(n, p):
    row = [F(1)]
    for _ in range(n):
        row = [x + y for x, y in zip([F(0)] + [p * x for x in row],
                                    [(1 - p) * x for x in row] + [F(0)], strict=True)]
    return row


def contrast(n, gap, drift, sign, d=None, midpoint=F(1, 2), orientation_mass=F(1, 2)):
    """Law of n times the signed-fraction contrast."""
    if d is None:
        d = n
    require(0 <= d <= n and (n - d) % 2 == 0, "infeasible contrast magnitude")
    law = defaultdict(F)
    for orientation, mass in ((-1, 1 - orientation_mass), (1, orientation_mass)):
        larger = (n + orientation * d) // 2
        p = midpoint + (drift + sign * gap) / 2
        q = midpoint + (drift - sign * gap) / 2
        pooled = [F(0)] * (n + 1)
        for i, x in enumerate(binomial(larger, p)):
            for j, y in enumerate(binomial(n - larger, q)):
                pooled[i + j] += x * y
        left = (n - orientation * d) // 2
        second = [F(0)] * (n + 1)
        p -= drift
        q -= drift
        for i, x in enumerate(binomial(left, p)):
            for j, y in enumerate(binomial(n - left, q)):
                second[i + j] += x * y
        for i, x in enumerate(pooled):
            for j, y in enumerate(second):
                law[orientation * (i - j)] += mass * x * y
    require(sum(law.values()) == 1, "contrast law is not normalized")
    return law


def fair_tie_controls():
    schedule = (
        (2, 2, 1, F(1, 2), 1),
        (3, 1, 2, F(3, 8), -1),
        (4, 0, 0, F(5, 8), 1),
        (5, 3, 1, F(9, 16), -1),
    )

    def dominance(plus, minus):
        lower_plus = lower_minus = F(0)
        points = sorted(plus.keys() | minus.keys())
        for point in points:
            lower_plus += plus.get(point, 0)
            lower_minus += minus.get(point, 0)
            require(lower_plus <= lower_minus, "count threshold violates stochastic dominance")
        require(lower_plus == lower_minus == 1, "threshold law is not normalized")
        return len(points)

    exact_risks = []
    thresholds = 0
    for gap, delta in ((F(1, 2**12), F(0)), (F(1, 64), F(1, 64)),
                       (GAP_CAP, F(1, 64)), (GAP_CAP, F(1, 8))):
        laws = ({0: F(1)}, {0: F(1)})
        for n, d, weight, midpoint, drift_sign in schedule:
            drift = drift_sign * delta
            for orientation_mass in (F(0), F(1)):
                thresholds += dominance(
                    contrast(n, gap, drift, 1, d, midpoint, orientation_mass),
                    contrast(n, gap, drift, -1, d, midpoint, orientation_mass),
                )
            updated = (defaultdict(F), defaultdict(F))
            for sign, previous, next_law in zip((1, -1), laws, updated, strict=True):
                for old, mass in previous.items():
                    for step, p in contrast(n, gap, drift, sign, d, midpoint).items():
                        next_law[old + F(weight * step, n)] += mass * p
            laws = updated
        plus, minus = laws
        thresholds += dominance(plus, minus)
        require(plus == {-point: p for point, p in minus.items()}, "fair reflection failed")
        risk = plus.get(0, F(0)) / 2 + sum(p for point, p in plus.items() if point < 0)
        require(risk <= F(1, 2), "fair-tie risk exceeded one half")
        exact_risks.append(round(10**6 * risk))
    biased = contrast(1, GAP_CAP, -F(1, 2), 1, orientation_mass=F(1))
    biased_risk = biased[0] / 2 + biased[-1]
    require(biased_risk > F(1, 2), "asymmetric orientation control did not fail")
    return {"risks_ppm": exact_risks, "thresholds": thresholds,
            "fixed_orientation_risk": str(biased_risk)}


def holdout_control():
    # An exact toy gate at one lattice unit. This is below the asymptotic
    # M* regime, so the check concerns the gate, inclusivity and composition.
    n = 16
    delta = GAP_CAP
    h = delta / 8
    ppm = []
    for sign in (-1, 1):
        first = contrast(n, delta, delta, sign)
        holdout = contrast(n, delta, -delta, sign, d=14)
        reversal_risk = sum(
            p * (F(1, 2) if x == 0
                 else int(sign * x * (1 if abs(F(x, n)) > 3 * h / 2 else -1) < 0))
            for x, p in holdout.items()
        )
        confident_wrong = sum(p for x, p in first.items() if sign * x <= -1)
        composed = confident_wrong + first[0] * reversal_risk
        require(0 < first[-1] and 0 < first[1], "threshold atoms were absent")
        enumerated = sum(
            p * q * (int(sign * x < 0) if x != 0
                     else F(1, 2) if y == 0
                     else int(sign * y * (1 if abs(F(y, n)) > 3 * h / 2 else -1) < 0))
            for x, p in first.items() for y, q in holdout.items()
        )
        require(composed == enumerated, "gate and holdout decomposition failed")
        ppm.append(round(10**6 * composed))
    require(ppm[0] == ppm[1], "holdout reflection failed")
    return ppm[0]


def below_boundary_control():
    delta = F(1, 64)
    a = delta / 2
    side = 2**20
    m_index = (side // 64).bit_length()
    _, log_m_upper = log_interval(F(m_index))
    tau_upper = delta / 8
    noise = delta / 8
    require((1 + log_m_upper) / side**2 < tau_upper**2, "threshold enclosure failed")
    # With one first-stage pair and adverse orientation, the conditional
    # mean is -delta/2. Every value in this interval is confidently wrong.
    require(a - delta + noise < -tau_upper, "negative control missed false confidence")
    return True


if __name__ == "__main__":
    print(json.dumps({
        "below_boundary_false_confidence": below_boundary_control(),
        "crossing_cases": crossing_controls(),
        "exact_holdout_risk_ppm": holdout_control(),
        "fair_tie": fair_tie_controls(),
        "matching_strip_cases": strip_controls(),
        "sharp_prior": sharp_prior_controls(),
        "sharp_scales": sharp_scale_controls(),
        "threshold_cases": threshold_controls(),
    }, sort_keys=True, separators=(",", ":")))

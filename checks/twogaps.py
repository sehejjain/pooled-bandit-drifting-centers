"""Independent rational certificates for a finite two-gap separation."""

import json
from fractions import Fraction as F
from math import comb


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def exp_minus_interval(x):
    """Bounds on exp(-x) from the positive exponential Taylor series."""
    require(x > 0, "positive exponent required")
    term = total = F(1)
    for index in range(1, 41):
        term *= x / index
        total += term
    next_term = term * x / 41
    ratio = x / 42
    require(ratio < 1, "geometric remainder requires a smaller exponent")
    return 1 / (total + next_term / (1 - ratio)), 1 / total


def guaranteed(mean_lo, mean_hi, cutoff):
    """Correct on the entire open noise interval (-2,2)."""
    lo, hi = mean_lo - 2, mean_hi + 2
    # With a strict perturbation the two outer envelope endpoints cannot
    # be attained, so equality here is safe even though a zero tie is random.
    return (-cutoff <= lo and hi <= 0) or cutoff <= lo


def decision(z, cutoff):
    if z == 0:
        return 0
    sign = 1 if z > 0 else -1
    return sign if abs(z) > cutoff else -sign


def continuum():
    cells = [(0, 0), (0, 1), (1, 1), (1, 10), (10, 10), (10, 28), (28, 28)]
    unsafe_counts = []
    for left, right in cells:
        unsafe = []
        for sign in (-1, 1):
            for drift_sign in (-1, 1):
                possible_failures = 0
                for signal, cutoff in ((25, 5), (16, 14)):
                    for orientation in (-1, 1):
                        coeff = sign * drift_sign * orientation
                        means = [signal + coeff * (28 - k) for k in (left, right)]
                        lo, hi = min(means), max(means)
                        if not guaranteed(lo, hi, cutoff):
                            possible_failures += 1
                        elif left == right:
                            # Sign reversal commutes with the signed-coordinate
                            # analysis. Probe actual decision semantics as well.
                            for perturbation in (-F(199, 100), F(0), F(199, 100)):
                                require(decision(sign * (lo + perturbation), cutoff) == sign,
                                        "certified endpoint failed a signed decision")
                require(possible_failures <= 1, "multiple risky randomized choices")
                unsafe.append(possible_failures)
        unsafe_counts.append(max(unsafe))
    require(unsafe_counts == [0, 0, 0, 1, 0, 1, 0], "unexpected ambiguity geometry")
    # At k=10 the two adverse branches have signed means 7 and -2.
    # Closing the noise interval allows a wrong decision and a fair tie.
    require(decision(7 - 2, 5) == -1 and decision(-2 + 2, 14) == 0,
            "closed-noise boundary negative control failed")
    # Ordinary sign is wrong near the endpoint on the adverse branch.
    require(decision(-3, 5) == 1 and -3 < 0, "ordinary-sign control failed")
    return unsafe_counts


def parameters(side):
    n = side**2
    sigma = F(1, side)
    delta, low, high = 28 * sigma, 25 * sigma, F(61, 2) * sigma
    w = 2 * delta - low - high
    require(0 < w <= delta and delta / w == 56, "weighted overlap parameters failed")
    require(0 < low < high <= F(1, 32), "gap cap violated")
    require(delta <= F(1, 2), "drift cap violated")
    for fraction in (F(1), F(16, 25)):
        d = n * fraction
        require(d.denominator == 1 and (n - int(d)) % 2 == 0, "infeasible low-gap allocation")
        require(low * fraction / sigma in (25, 16), "incorrect nominal signal")

    # The two-gap overlap lemma uses a strip at the low positive gap,
    # translated into the support of the high negative gap. This affine
    # geometry is valid for all magnitudes, by checking the rectangle corners.
    for orientation in (-1, 1):
        for x in (F(0), w):
            for fraction in (F(0), F(1)):
                u = -orientation * (delta - x)
                other = u + orientation * (low + high) * fraction
                require(abs(u) <= delta and abs(other) <= delta, "matched strip escapes support")
                require(u + orientation * low * fraction == other - orientation * high * fraction,
                        "matched slot means are unequal")
                require(F(1, 4) <= (1 + u) / 2 <= F(3, 4), "invalid low center")
                require(F(1, 4) <= (1 + other) / 2 <= F(3, 4), "invalid high center")
    # All signed high-gap conditional means are at least this margin.
    margin = high - delta
    require(n * margin**2 == F(25, 4), "incorrect high-gap exponent")
    require(n * high**2 == F(3721, 4) and n * high**2 > 16,
            "incorrect aligned high-gap exponent")
    require(n * (2 * sigma)**2 == 4, "incorrect low-gap tail exponent")
    # Threshold equalities and zero are genuine points of the count lattice.
    for score in (0, 5, 14):
        count_difference = n * sigma * score
        require(count_difference.denominator == 1 and count_difference <= n,
                "threshold equality outside the count lattice")
    return {"n": n, "slack_condition": delta <= F(1, 64)}


def sharper_bounds(low_tail, high_tail):
    # With four equiprobable choices, charge one full error and only the
    # other three inclusive Hoeffding tails. Fair orientation at the high
    # gap averages two conditional swapped-binomial affinity bounds.
    low = F(1, 4) + F(3, 2) * low_tail
    _, aligned_tail = exp_minus_interval(F(16))
    high = (high_tail + aligned_tail) / 4
    low_target = F(2775, 10000)
    high_target = F(483, 10**6)
    require(low < low_target and high < high_target, "sharper oracle risk bounds failed")
    # Retaining at least four fifths of each optimal exponent would imply
    # these upper bounds on the corresponding risks via fifth powers.
    low_four_fifths = F(359, 1000)
    high_four_fifths = F(223, 100000)
    require(low_target**4 < low_four_fifths**5, "low-gap exponent comparison failed")
    require(high_target**4 < high_four_fifths**5, "high-gap exponent comparison failed")
    weighted = low_four_fifths + 56 * high_four_fifths
    require(weighted == F(48388, 100000) < F(31, 64),
            "two-gap exponent contradiction failed")
    return {
        "low_upper_ppm": -(-low*10**6//1),
        "high_upper_ppm": -(-high*10**6//1),
        "weighted_four_fifths_upper_ppm": weighted*10**6//1,
    }


def swapped_binomial_controls():
    cases = 0
    for size in (1, 4, 12):
        for p, q in ((F(9, 16), F(7, 16)), (F(3, 4), F(5, 8)),
                     (F(1, 3), F(1, 3)), (F(2, 5), F(1, 4))):
            first = [comb(size, i)*p**i*(1-p)**(size-i) for i in range(size+1)]
            second = [comb(size, i)*q**i*(1-q)**(size-i) for i in range(size+1)]
            risk = sum(first[i]*second[j]*(1 if i < j else F(1, 2) if i == j else 0)
                       for i in range(size+1) for j in range(size+1))
            bayes = sum(min(first[i]*second[j], second[i]*first[j])
                        for i in range(size+1) for j in range(size+1))/2
            require(risk == bayes, "binomial swap does not admit the fair-tie sign test")
            require(risk <= (1-(p-q)**2)**size/2, "binomial swap affinity bound failed")
            cases += 1
    return cases


if __name__ == "__main__":
    cases = [parameters(side) for side in (1000, 2000)]
    geometry = continuum()
    _, low_tail = exp_minus_interval(F(4))
    _, high_bound = exp_minus_interval(F(25, 4))
    low_bound = F(1, 4) + 2 * low_tail
    conditional_floor = F(31, 64) - 56 * high_bound
    require(low_bound < F(2867, 10000), "known-low upper bound failed")
    require(conditional_floor > F(3762, 10000), "common-policy low floor failed")
    require(low_bound < conditional_floor, "no strict separation")
    print(json.dumps({
        "cases": cases,
        "cell_ambiguous_choices": geometry,
        "high_upper_ppm": -(-high_bound * 10**6 // 1),
        "known_low_upper_ppm": -(-low_bound * 10**6 // 1),
        "common_low_floor_ppm": conditional_floor * 10**6 // 1,
        "sharper": sharper_bounds(low_tail, high_bound),
        "swapped_binomial_cases": swapped_binomial_controls(),
    }, sort_keys=True, separators=(",", ":")))

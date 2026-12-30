"""Independent rational checks for the two-pair finite comparison."""

import json
from fractions import Fraction as F
from math import comb


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decimal_up(value, digits):
    scale = 10**digits
    units = -(-value.numerator * scale // value.denominator)
    return f"{units // scale}.{units % scale:0{digits}d}"


def exp_interval(x):
    """Enclose e^(-x) using the positive series and a geometric remainder."""
    require(0 <= x < 65, "exponential argument outside remainder scope")
    term = total = F(1)
    for k in range(1, 65):
        term *= x / k
        total += term
    first_omitted = term * x / 65
    remainder = first_omitted / (1 - x / 66)
    return 1 / (total + remainder), 1 / total


def walk(n, q):
    mass = [F(1)]
    derivative = [F(0)]
    for _ in range(n):
        new_mass = [F(0)] * (len(mass) + 2)
        new_derivative = [F(0)] * len(new_mass)
        for i, probability in enumerate(mass):
            for step, weight, slope in ((0, q, 1), (1, 1 - 2 * q, -2), (2, q, 1)):
                new_mass[i + step] += probability * weight
                new_derivative[i + step] += derivative[i] * weight + probability * slope
        mass, derivative = new_mass, new_derivative
    return mass, derivative


def binomial(n, p):
    return [comb(n, y) * p**y * (1 - p)**(n - y) for y in range(n + 1)]


def wrong_tail(first, second, cutoff):
    return sum(p * q for i, p in enumerate(first) for j, q in enumerate(second) if i - j < -cutoff)


def walk_controls():
    cases = coupling = edges = 0
    for n in range(1, 11):
        fair, _ = walk(n, F(1, 4))
        require(fair == binomial(2 * n, F(1, 2)), "fair walk differs from binomial")
        for j in range(1, n + 1):
            tail, upper = fair_tail(n, j)
            require(tail == sum(fair[n + j:]) <= upper, "geometric bound on small tail")
            if j == n:
                require(tail == upper == F(1, 4**n), "geometric endpoint equality")
            edges += 1
        for q in (F(0), F(1, 32), F(1, 8), F(3, 16), F(1, 4)):
            mass, derivative = walk(n, q)
            old, _ = walk(n - 1, q)
            require(sum(mass) == 1 and mass == mass[::-1], "invalid walk mass")
            require(all(a >= b for a, b in zip(mass[n:], mass[n + 1:])), "walk not unimodal")
            for j in range(1, n + 2):
                def old_at(x):
                    index = n - 1 + x
                    return old[index] if 0 <= index < len(old) else 0

                slope = sum(derivative[n + j:])
                require(slope == n * (old_at(j - 1) - old_at(j)) >= 0, "tail derivative identity")
                require(sum(mass[n + j:]) <= sum(fair[n + j:]), "fair walk tail majorization")
                cases += 1
        for p0 in (F(1, 4), F(1, 2), F(3, 4)):
            for p1 in (p0, (1 + p0) / 2, F(1)):
                a, b = binomial(n, p1), binomial(n, p0)
                equal, _ = walk(n, p0 * (1 - p0))
                for cutoff in (0, 1, n - 1, n):
                    tail = wrong_tail(a, b, cutoff)
                    require(tail <= sum(equal[n + cutoff + 1:]) <= sum(fair[n + cutoff + 1:]),
                            "coupling or strict-tail bound")
                    coupling += 1
    for j in (0, 11):
        try:
            fair_tail(10, j)
        except ValueError:
            edges += 1
        else:
            raise ValueError("geometric cutoff outside support accepted")
    return cases, coupling, edges


def fair_tail(n, j):
    """Return Pr(S>=j) and its geometric upper bound for j in [1,n]."""
    require(1 <= j <= n, "geometric cutoff outside support")
    first = comb(2 * n, n - j)
    ratio = F(n - j, n + j + 1)
    upper = F(first, 4**n) / (1 - ratio)
    term = total = first
    for k in range(n - j, 0, -1):
        numerator = term * k
        denominator = 2 * n - k + 1
        term, rem = divmod(numerator, denominator)
        require(rem == 0, "nonintegral binomial recurrence")
        total += term
    actual = F(total, 4**n)
    require(actual <= upper, "geometric majorant underestimates tail")
    return actual, upper


def benchmark_controls():
    """Enumerate the matched prior for small feasible signed magnitudes."""
    gap = F(1, 32)
    threshold = F(31, 64)
    count = 0
    for n in (4, 5, 6):
        for d in range(n % 2, n + 1, 2):
            m = gap * d / n
            for s in (-1, 1):
                def pair_law(sign, u):
                    slots = []
                    for orientation in (s, -s):
                        center = (1 + orientation * s * u) / 2
                        first = binomial((n + orientation * d) // 2, center + sign * gap / 2)
                        second = binomial((n - orientation * d) // 2, center - sign * gap / 2)
                        mass = [F(0)] * (n + 1)
                        for i, p in enumerate(first):
                            for j, q in enumerate(second):
                                mass[i + j] += p * q
                        slots.append(mass)
                    return [p * q for p in slots[0] for q in slots[1]]

                plus = pair_law(1, -s * m)
                minus = pair_law(-1, s * m)
                require(sum(plus) == sum(minus) == 1, "invalid prior component")
                conditional = sum(min(p, q) for p, q in zip(plus, minus, strict=True))
                require(conditional >= 1 - 32 * gap**2, "matched half-prior overlap")
                other_plus = pair_law(1, s * m)
                other_minus = pair_law(-1, -s * m)
                mixture = sum(min(p + a, q + b) / 2 for p, q, a, b in
                              zip(plus, minus, other_plus, other_minus, strict=True))
                require(mixture >= conditional / 2 >= threshold, "mixture overlap")
                count += 1
    return count


def certificate():
    n, j, delta = 8192, 160, F(1, 32)
    N, t = n * delta**2, F(j, n) / delta
    require(N == 8 and t == F(5, 8), "threshold normalization")
    weak, geometric = fair_tail(n, j)
    strict, _ = fair_tail(n, j + 1)
    require(weak - strict == F(comb(2 * n, n - j), 4**n), "strict cutoff edge")
    uniform_tail = F(1, 125)
    require(strict <= weak <= geometric < uniform_tail, "uniform wrong decision tail")

    # Reconstruct the one-pair envelope in Proposition 3 at N=8.
    one_pair = (1 + exp_interval(N)[1] + max(1 / N, exp_interval((N - 1) / 2)[1])) / 5
    fallback = F(2251, 10000)
    require(one_pair < fallback, "second-pair envelope")

    def H(c):
        require(0 <= c <= 2, "signed mean outside support")
        wrong = min(uniform_tail, exp_interval(N * (c + t)**2)[1])
        defer = exp_interval(N * max(0, c - t)**2)[1]
        return wrong + fallback * defer

    # Each summand in H is nonincreasing. On [lo,hi] the two orientations
    # therefore have respective upper bounds H(lo) and H(2-hi).
    knots = [F(value, 32) for value in (0, 16, 23, 26, 29, 32)]
    expected_ceilings = [F(value, 10**6) for value in (116797, 116160, 113863, 104364, 96315)]
    bounds = [(H(lo) + H(2 - hi)) / 2 for lo, hi in zip(knots, knots[1:])]
    require(all(bound < ceiling for bound, ceiling in zip(bounds, expected_ceilings, strict=True)),
            "interval ceiling failed")

    component = (1 - 32 * delta**2) / 2
    benchmark = component**2 / 2
    require(component == F(31, 64) and benchmark == F(961, 8192), "fixed-magnitude benchmark")
    upper = max(bounds)
    require(upper < F(146, 1250) < benchmark, "strict finite separation")

    # Coarser partition fails even with rigorous LOWER bounds on the exponentials.
    # Its failure distinguishes the finite certificate from a vacuous arithmetic test.
    def H_lower(c):
        return (min(uniform_tail, exp_interval(N * (c + t)**2)[0])
                + fallback * exp_interval(N * max(0, c - t)**2)[0])

    require((H_lower(F(0)) + H_lower(F(1))) / 2 > benchmark, "coarse partition negative control")
    # Using an unproved wider q range invalidates derivative nonnegativity.
    mass, derivative = walk(3, F(1, 2))
    require(mass[3] < mass[4] and sum(derivative[4:]) > 0 and sum(derivative[5:]) < 0,
            "invalid-q negative control")
    return {"strict_tail_up": decimal_up(strict, 8), "weak_tail_up": decimal_up(weak, 8),
            "geometric_tail_up": decimal_up(geometric, 8), "fallback_up": decimal_up(one_pair, 8),
            "interval_bounds_up": [decimal_up(x, 6) for x in bounds],
            "risk_up": decimal_up(upper, 8), "benchmark": str(benchmark), "negative_controls": 2}


def main():
    cases, coupling, edges = walk_controls()
    result = certificate()
    print(json.dumps({"status": "pass", "tail_derivative_checks": cases, "coupling_checks": coupling,
                      "geometric_edge_checks": edges, "benchmark_actions": benchmark_controls(),
                      **result}, separators=(",", ":")))


if __name__ == "__main__":
    main()

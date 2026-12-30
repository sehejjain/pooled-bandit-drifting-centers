"""Rational checks for fractional and absolute caps with variable pair sizes."""

import json
from fractions import Fraction as F
from functools import cache
from itertools import product


GAP = F(1, 32)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def feasible(n, d):
    return 0 <= d <= n and (n - d) % 2 == 0


def q(n, m, delta):
    return m**2 / (F(1, n) + delta**2)


def continuous(h, baseline, deficit):
    """Test h >= (1/sqrt(baseline)+deficit)/2 by squaring safely."""
    difference = 2 * h - deficit
    return difference >= 0 and baseline * difference**2 >= 1


def aligned_strip(m, delta):
    h = delta - m
    for orientation in (-1, 1):
        critical = {-h / 2, h / 2} | {point for point in (-m, m) if abs(point) <= h/2}
        for x in critical:
            u = -orientation * m + x
            other = orientation * m + x
            require(abs(u) <= delta and abs(other) <= delta, "matched strip escaped support")
            require(orientation * m + (u - other) / 2 == 0, "matched slot means differ")
            require(delta - abs(u) <= 3*h/2 and delta - abs(other) <= 3*h/2,
                    "matched density lower bound failed")


def fractional():
    cases = {"actions": 0, "prescribed": 0, "continuous": 0, "endpoint": 0, "zero": 0}
    for reference in range(1, 15):
        for cap in range(reference + 1):
            if not feasible(reference, cap):
                continue
            a = GAP * F(cap, reference)
            for delta in {F(0), a / 2, a, a + F(1, 1024), F(1, 2)}:
                deficit = max(0, delta - a)
                v = reference * max(0, a - delta)**2
                for n in range(1, reference + 1):
                    for d in range(n + 1):
                        if not feasible(n, d) or d * reference > cap * n:
                            continue
                        m = GAP * F(d, n)
                        require(m <= a and q(n, m, delta) <= q(reference, a, delta),
                                "fractional information weight exceeds reference")
                        cases["actions"] += 1
                        if d * reference == cap * n:
                            z = max(0, a - delta)
                            require(n * z**2 <= v, "prescribed residual exceeds reference")
                            cases["prescribed"] += 1
                        h = delta - m
                        if delta == 0:
                            require(n * m**2 <= v, "zero-drift fractional residual too large")
                            cases["zero"] += 1
                        elif continuous(h, reference, deficit):
                            require(h >= 0 and h >= deficit, "invalid fractional continuous branch")
                            aligned_strip(m, delta)
                            cases["continuous"] += 1
                        else:
                            require(n * h**2 <= 1 + v, "fractional endpoint residual too large")
                            cases["endpoint"] += 1
    return cases


def absolute():
    cases = {"actions": 0, "continuous": 0, "extra_continuous": 0,
             "endpoint_near": 0, "endpoint_far": 0, "zero": 0}
    for cap in range(1, 15):
        a = GAP
        for delta in (F(0), GAP / 4, GAP / 2, GAP, GAP * 2, F(1, 2)):
            deficit = max(0, delta - a)
            v = cap * max(0, a - delta)**2
            for n in range(1, 6 * cap + 1):
                for d in range(min(n, cap) + 1):
                    if not feasible(n, d):
                        continue
                    m = a * F(d, n)
                    require(n * m**2 <= cap * a**2 and m <= a, "absolute energy cap violated")
                    require(q(n, m, delta) <= q(cap, a, delta), "absolute weight exceeds reference")
                    cases["actions"] += 1
                    h = delta - m
                    if not delta:
                        require(n * m**2 <= v, "zero-drift absolute residual too large")
                        cases["zero"] += 1
                    elif continuous(h, cap, deficit):
                        require(h >= deficit, "invalid absolute continuous branch")
                        aligned_strip(m, delta)
                        cases["continuous"] += 1
                    elif h >= delta / 2:
                        # lambda > 2h implies lambda+3h/2 < 7lambda/4;
                        # log(1+delta/lambda) <= delta/lambda.
                        require(h / (7 * delta) >= F(1, 14), "extra continuous mass too small")
                        aligned_strip(m, delta)
                        cases["extra_continuous"] += 1
                    elif a <= 2 * delta:
                        require(m > delta / 2 and n <= 4 * cap, "near endpoint size bound failed")
                        require(n * h**2 <= 4 * (1 + v), "near endpoint residual too large")
                        cases["endpoint_near"] += 1
                    else:
                        require(m > delta / 2 and abs(h) <= m, "far endpoint residual sign failed")
                        require(n * h**2 <= cap * a**2 <= 4 * v, "far endpoint residual too large")
                        cases["endpoint_far"] += 1
    return cases


@cache
def binomial(n, p):
    row = [F(1)]
    for _ in range(n):
        row = [x + y for x, y in zip([(1-p)*x for x in row] + [F(0)],
                                    [F(0)] + [p*x for x in row], strict=True)]
    return row


def pooled(n, signed_d, gap, center):
    law = [F(0)] * (n + 1)
    for i, p in enumerate(binomial((n + signed_d) // 2, center + gap / 2)):
        for j, weight in enumerate(binomial((n - signed_d) // 2, center - gap / 2)):
            law[i+j] += p * weight
    return law


@cache
def pair(n, d, orientation, sign):
    law = {}
    delta = GAP / 2
    for u in (delta, -delta):
        first = pooled(n, orientation*d, sign*GAP, (1+u)/2)
        second = pooled(n, -orientation*d, sign*GAP, (1-u)/2)
        for (i, p), (j, weight) in product(enumerate(first), enumerate(second)):
            law[i, j] = law.get((i,j), F(0)) + p*weight/2
    require(sum(law.values()) == 1, "pair law is not normalized")
    return law


def stopped_transcripts():
    # Fractional cap 2/4. First balanced size-two pair, then stop on a tie
    # or select size three or four based on the ordering of the two counts.
    terminals = []

    def visit(path, plus, minus, common, action):
        n, d = action
        require(demands(n, d), "adaptive action exceeds fractional cap")
        for orientation in (-1, 1):
            p = pair(n, d, orientation, 1)
            qlaw = pair(n, d, orientation, -1)
            for i, j in p:
                left, right = p[i,j]/2, qlaw[i,j]/2
                reach = (plus*left, minus*right, common*min(left, right))
                if path or i == j:
                    terminals.append(reach)
                else:
                    visit(((orientation,i,j),), *reach, (3,1) if i < j else (4,2))

    def demands(n, d):
        return n <= 4 and feasible(n,d) and 2*d <= n

    visit((), F(1), F(1), F(1), (2,0))
    require(sum(p for p,_,_ in terminals) == sum(q for _,q,_ in terminals) == 1,
            "adaptive transcript mass not normalized")
    local_product = sum(c for _,_,c in terminals)
    transcript = sum(min(p,q) for p,q,_ in terminals)
    require(transcript >= local_product, "conditional minimum composition failed")
    return {"leaf_count": len(terminals), "overlap_floor_ppm": local_product * 10**6 // 1}


def maximum_size_counterexample():
    # At N=2r, the cap is at cancellation. At r, full magnitude has margin.
    for cap in (8192, 2**20, 2**30):
        reference = 2 * cap
        delta = GAP / 2
        signal_maxsize = GAP * F(cap, reference)
        require(signal_maxsize == delta and feasible(reference, cap), "maximum-size premise failed")
        signal_short = GAP
        require(feasible(cap, cap) and cap*(signal_short-delta)**2 == cap*GAP**2/4,
                "short-size margin failed")
        require(q(cap, signal_short, delta) > q(reference, signal_maxsize, delta),
                "maximum-size substitution negative control failed")
    return 3


def endpoint_branch_counterexample():
    # The fractional endpoint residual cannot be used when sizes are
    # unbounded under an absolute cap. The added continuous branch is vital.
    cap, n = 2, 2**30
    delta, m = GAP, F(0)
    h = delta-m
    v = F(0)
    require(feasible(n, 0) and h >= delta/2 and not continuous(h, cap, F(0)),
            "extra continuous branch negative control missed its case")
    require(n*h**2 > 4*(1+v), "invalid endpoint extension still satisfied the residual bound")
    return True


if __name__ == "__main__":
    print(json.dumps({"fractional": fractional(), "absolute": absolute(),
                      "adaptive": stopped_transcripts(),
                      "endpoint_branch_negative_control": endpoint_branch_counterexample(),
                      "maximum_size_counterexamples": maximum_size_counterexample()},
                     sort_keys=True, separators=(",", ":")))

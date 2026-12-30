"""Rational geometry checks for the cancellation boundary."""

import json
from fractions import Fraction as F
from itertools import product


GAP = F(1, 32)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def geometry(side, r, delta):
    n = side**2
    require(0 <= r <= n and (n - r) % 2 == 0, "invalid cap")
    sigma = F(1, side)
    a = GAP * r / n
    lam = sigma + max(0, delta - a)
    ratio = max(F(1), delta / lam)
    m_index = 1
    while ratio >= 2**m_index:
        m_index += 1
    require(2**(m_index - 1) <= ratio < 2**m_index, "incorrect M boundary")
    require(1 + delta / lam <= 2**(m_index + 1), "incorrect logarithm bound")
    require(n * lam**2 >= 1, "tail conversion failed")

    h = delta / 8
    distances = []
    while h > 0 and h**2 >= delta * lam:
        target = delta - h
        steps = (target * n / GAP - n % 2) // 2
        d = n % 2 + 2 * steps
        m = GAP * d / n
        require(0 < d <= r and (n - d) % 2 == 0, "rounded outside the feasible grid")
        require(m <= target < m + 2 * GAP / n, "incorrect round down")
        distance = delta - m
        require(h <= distance <= 17 * h / 16 <= delta / 6, "rounded distance bound failed")
        require(delta - distance - distance / 4 > 3 * distance / 2,
                "favorable orientation crossed threshold")
        require(-distance - distance / 4 > -3 * distance / 2
                and -distance / 2 + distance / 4 < 0
                and 2 * distance - distance / 4 > 3 * distance / 2,
                "adverse orientation crossed threshold")
        # For a true gap w times the known minimum, a small transformed
        # discrepancy k' implies w <= delta / (delta - h/2).
        largest_multiplier = delta / (delta - distance / 2)
        require(1 <= largest_multiplier <= F(12, 11), "gap multiplier bound failed")
        require(-largest_multiplier * distance - distance / 4 > -3 * distance / 2,
                "unknown gap escapes the reversal region")
        distances.append(distance)
        h /= 16
    require(all(x > 6 * y for x, y in zip(distances, distances[1:])), "ambiguity overlap")
    if m_index >= 7:
        require(m_index <= 16 * len(distances) <= 16 * m_index, "target count vs M failed")
    if m_index > 1:
        require(a**2 / (sigma**2 + delta**2) >= F(1, 5), "contrast backstop failed")

    # Probe the feasible grid around h=lambda/2, h=0 and both endpoints.
    probes = {n % 2, r}
    for target in (delta - lam / 2, delta):
        step = (target * n / GAP - n % 2) // 2
        probes.update(n % 2 + 2 * (step + offset) for offset in (-1, 0, 1, 2))
    branches = {"continuous": 0, "endpoint": 0, "zero": 0}
    for d in sorted(probes):
        if not 0 <= d <= r:
            continue
        m = GAP * d / n
        h = delta - m
        if delta == 0:
            branches["zero"] += 1
            require(n * m**2 <= n * a**2, "zero-drift residual exceeds cap")
        elif h >= lam / 2:
            branches["continuous"] += 1
            require(lam + 3 * h / 2 <= 7 * h / 2, "density denominator bound failed")
            for s in (-1, 1):
                points = {-h / 2, h / 2} | {x for x in (-m, m) if abs(x) <= h / 2}
                for x in points:
                    u, u_other = -s * m + x, s * m + x
                    require(s * m + (u - u_other) / 2 == 0, "means did not align")
                    for center in (u, u_other):
                        require(abs(center) <= delta, "matched prior escaped support")
                        require(lam + delta - abs(center) <= lam + 3 * h / 2,
                                "density lower bound failed")
        else:
            branches["endpoint"] += 1
            v = n * max(0, a - delta)**2
            require(n * h**2 <= 1 + v, "endpoint residual too large")
            if h >= 0:
                require(max(0, delta - a) <= h < sigma, "positive endpoint branch failed")
            else:
                require(-h <= max(0, a - delta), "negative endpoint branch failed")
    return {"n": n, "r": r, "delta": str(delta), "M": m_index,
            "targets": len(distances), "overlap_probes": branches}


def experiments():
    results = []
    for side in (1024, 1025, 65537, 2**28 + 1):
        n = side**2
        r = n - 2 * (n // 16)
        a = GAP * r / n
        sigma = F(1, side)
        for delta in (F(0), a - sigma / 2, a, a + sigma / 2, a + 2 * sigma, F(1, 2)):
            results.append(geometry(side, r, delta))
    side = 4096
    n = side**2
    for m in (2, 7):
        cut = F(2**(m - 1), side)
        for step, expected in ((-1, m - 1), (0, m), (1, m)):
            row = geometry(side, n, cut + F(step, n))
            require(row["M"] == expected, "wrong truncation at a dyadic cut")
            results.append(row)
    totals = {key: sum(row["overlap_probes"][key] for row in results)
              for key in ("continuous", "endpoint", "zero")}
    require(all(totals.values()), "test omitted an overlap branch")
    require(any(row["targets"] > 1 for row in results), "test omitted multiple scales")
    return results


def limited_support():
    """Check action-targeted priors for two laws on the odd size-five grid."""
    n = 5

    def count_law(imbalance, sign, u):
        masses = [F(1)]
        for arm in (1, -1):
            p = (1 + u + sign * arm * GAP) / 2
            for _ in range((n + arm * imbalance) // 2):
                masses = [x + y for x, y in zip(
                    [(1 - p) * m for m in masses] + [F(0)],
                    [F(0)] + [p * m for m in masses], strict=True)]
        return masses

    output = []
    for design in ({1: F(3, 4), 3: F(1, 4)}, {1: F(1, 3), 3: F(1, 3), 5: F(1, 3)}):
        target = max(design, key=design.get)
        weight = design[target]
        require(weight >= F(1, len(design)), "largest atom too small")
        prior_u = GAP * target / n
        overlap = F(0)
        target_overlap = F(0)
        for d, s in product(design, (-1, 1)):
            laws = []
            for sign in (1, -1):
                terms = [
                    (count_law(s * d, sign, u), count_law(-s * d, sign, -u))
                    for u in (-prior_u, prior_u)
                ]
                law = [sum(first[i] * second[j] / 2 for first, second in terms)
                       for i, j in product(range(n + 1), repeat=2)]
                require(sum(law) == 1, "limited-support law not normalized")
                laws.append(law)
            conditional = sum(min(p, q) for p, q in zip(*laws, strict=True))
            overlap += design[d] * conditional / 2
            if d == target:
                require(conditional >= F(1, 8), "targeted pair overlap too small")
                target_overlap += weight * conditional / 2
        require(overlap >= target_overlap >= F(1, 8 * len(design)), "support-size lower bound failed")
        output.append({"support_size": len(design), "target": target, "risk": str(overlap / 2)})
    return output


if __name__ == "__main__":
    print(json.dumps({"geometry": experiments(), "limited_support": limited_support()},
                     sort_keys=True, separators=(",", ":")))

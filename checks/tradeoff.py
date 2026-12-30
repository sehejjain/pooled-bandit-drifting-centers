"""Exact finite controls for the two-gap weighted overlap."""

import json
from fractions import Fraction as F
from functools import cache


CAP = F(1, 32)
TV_BOUND = 32 * CAP**2
OVERLAP = (1 - TV_BOUND) / 2


def require(condition, label):
    if not condition:
        raise ValueError(label)


def convolve(left, right):
    result = [F(0)] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b
    return result


@cache
def slot_polynomials(n, d, signed_gap, slot):
    """Return one polynomial in U for each possible count."""
    rows = [[F(1)]]
    for i in range(n):
        p = (1 + (signed_gap if i < (n + d) // 2 else -signed_gap)) / 2
        slope = F(slot, 2)
        updated = [[F(0)] * (i + 2) for _ in range(i + 2)]
        for y, row in enumerate(rows):
            for k, a in enumerate(row):
                updated[y][k] += (1 - p) * a
                updated[y][k + 1] -= slope * a
                updated[y + 1][k] += p * a
                updated[y + 1][k + 1] += slope * a
        rows = updated
    return rows


@cache
def pair_polynomials(n, d, signed_gap):
    return tuple(convolve(a, b) for a in slot_polynomials(n, d, signed_gap, 1)
                 for b in slot_polynomials(n, -d, signed_gap, -1))


def integrate(polynomials, lo, hi):
    # Also accept a point mass for conditional-law checks.
    moments = [lo**k if lo == hi else (hi**(k + 1) - lo**(k + 1)) / ((hi - lo) * (k + 1))
               for k in range(len(polynomials[0]))]
    result = tuple(sum(a * b for a, b in zip(row, moments, strict=True)) for row in polynomials)
    require(all(p > 0 for p in result) and sum(result) == 1, "invalid pair law")
    return result


def means(n, pmf):
    return tuple(sum(divmod(i, n + 1)[slot] * p for i, p in enumerate(pmf))
                 for slot in (0, 1))


def overlap(p, q, weight=F(1)):
    return sum(min(a, weight * b) for a, b in zip(p, q, strict=True))


def check_parameters(n, r, delta, low, high):
    require(n >= 1 and 0 < r <= n and (n - r) % 2 == 0, "invalid cap parity or magnitude")
    require(0 < delta <= F(1, 2) and 0 < low < high <= CAP, "inadmissible drift or gap")
    width = 2 * delta - (low + high) * F(r, n)
    require(0 < width <= delta, "invalid strip width")
    return width


@cache
def check_action(n, r, delta, low, high, s, d):
    width = check_parameters(n, r, delta, low, high)
    require(s in (-1, 1) and 0 <= d <= r and (n - d) % 2 == 0, "infeasible action")
    weight = delta / width
    shift = s * (low + high) * F(d, n)
    low_poly, high_poly = (pair_polynomials(n, s * d, gap) for gap in (low, -high))
    left = integrate(low_poly, -delta, -delta + width)
    right = integrate(low_poly, delta - width, delta)
    low_total = tuple((p + q) / 2 for p, q in zip(left, right, strict=True))
    high_total = integrate(high_poly, -delta, delta)
    endpoints = sorted((-s * delta, -s * (delta - width)))
    image = [endpoint + shift for endpoint in endpoints]
    require(-delta <= image[0] < image[1] <= delta, "translated strip goes outside center support")

    distances = []
    for x in (F(0), width / 3, width):
        u = -s * (delta - x)
        p = integrate(low_poly, u, u)
        q = integrate(high_poly, u + shift, u + shift)
        require(means(n, p) == means(n, q), "translated conditional means do not match")
        tv = 1 - overlap(p, q)
        require(0 <= tv <= TV_BOUND, "conditional equal-mean TV bound")
        if d == n:
            require(tv == 0, "pure allocations with equal means have different laws")
        else:
            require(tv > 0, "heterogeneous unequal-gap laws lost all difference")
        distances.append(tv)

    low_strip = left if s == 1 else right
    high_strip = integrate(high_poly, *image)
    require(1 - overlap(low_strip, high_strip) <= TV_BOUND, "translated mixture TV bound")
    for p, q, p_strip, q_strip in zip(low_total, high_total, low_strip, high_strip, strict=True):
        require(2 * p >= p_strip and 2 * weight * q >= q_strip, "strip contribution exceeds mixture")
    weighted_overlap = overlap(low_total, high_total, weight)
    require(weighted_overlap >= overlap(low_strip, high_strip) / 2 >= OVERLAP,
            "weighted overlap bound")
    return low_total, high_total, weighted_overlap, max(distances)


def check_actions():
    controls = [(1, 1, F(3, 64), F(1, 64), CAP),  # w = delta, pure odd
                (4, 4, F(1, 32), F(1, 64), CAP),  # full even cap and balance
                (5, 3, F(1, 64), F(1, 64), CAP),  # interior odd cap
                (6, 4, F(1, 64) + F(1, 65536), F(1, 64), CAP)]  # very narrow strip
    output = []
    for n, r, delta, low, high in controls:
        width = check_parameters(n, r, delta, low, high)
        actions = [(s, d) for s in (-1, 1) for d in range(n % 2, r + 1, 2)]
        laws = [check_action(n, r, delta, low, high, *action) for action in actions]
        output.append({"n": n, "r": r, "w": str(width), "K": str(delta / width),
                       "actions": len(actions), "minimum_overlap": format(float(min(law[2] for law in laws)), ".8f"),
                       "maximum_conditional_TV": format(float(max(law[3] for law in laws)), ".8f")})
    return output


def check_adaptive_policy():
    n, r, low, high = 3, 3, F(1, 64), CAP
    delta = F(1001, 1002) * (low + high)
    weight = delta / check_parameters(n, r, delta, low, high)
    budget = 2
    total_overlap = low_error = high_error = F(0)
    low_total = high_total = product_overlap = F(0)
    leaves = stopped = 0
    for first_s in (-1, 1):
        p_first, q_first, _, _ = check_action(n, r, delta, low, high, first_s, r)
        for i, (p, q) in enumerate(zip(p_first, q_first, strict=True)):
            y1, y2 = divmod(i, n + 1)
            if y1 == y2:
                # Early stopping corresponds to deterministic padding under both laws.
                p_second, q_second = (F(1),), (F(1),)
                stopped += 1
            else:
                action = (1, 1) if y1 > y2 else (-1, 3)
                p_second, q_second, _, _ = check_action(n, r, delta, low, high, *action)
            for j, (a, b) in enumerate(zip(p_second, q_second, strict=True)):
                j1, j2 = divmod(j, n + 1)
                low_path, high_path = p * a / 2, q * b / 2
                common = min(low_path, weight**budget * high_path)
                path_product = min(p, weight * q) * min(a, weight * b) / 2
                require(common >= path_product, "weighted minimum failed to compose on a path")
                product_overlap += path_product
                total_overlap += common
                low_total += low_path
                high_total += high_path
                # An outcome-based decision shared by the two gap hypotheses.
                if first_s * (y1 - y2) + (j1 - j2) < 0:
                    low_error += low_path
                else:
                    high_error += high_path
                leaves += 1
    require(low_total == high_total == 1, "invalid adaptive transcript laws")
    require(low_error + weight**budget * high_error >= total_overlap >= product_overlap >= OVERLAP**budget,
            "adaptive weighted risk bound")
    require(OVERLAP**budget < total_overlap < 1, "adaptive check should have nontrivial overlap")
    return {"leaves": leaves, "stopped": stopped,
            "transcript_overlap": format(float(total_overlap), ".8f")}


def check_negative_controls():
    n, r, delta, low, high = 5, 3, F(1, 64), F(1, 64), CAP
    width = check_parameters(n, r, delta, low, high)
    shift = (low + high) * F(r, n)
    for s in (-1, 1):
        x = width + F(1, 65536)
        u = -s * (delta - x)
        require(abs(u) <= delta < abs(u + s * shift), "overwide strip matched inside support")
    low_poly = pair_polynomials(n, r, low)
    high_poly = pair_polynomials(n, r, -high)
    u = -delta
    p = integrate(low_poly, u, u)
    wrong = u + 2 * low * F(r, n)
    q = integrate(high_poly, wrong, wrong)
    require(means(n, p) != means(n, q), "substituting equal gaps preserved count means")
    invalid = [(n, r, delta, low, high, 1, 2),  # wrong parity
               (n, r, delta, low, high, 1, 5),  # exceeds cap
               (n, r, shift / 2, low, high, 1, r),  # zero width
               (n, r, F(1, 16), low, high, 1, r)]  # overlapping endpoint strips
    for probe in invalid:
        try:
            check_action(*probe)
        except ValueError:
            continue
        raise ValueError(f"invalid design accepted: {probe}")
    return len(invalid) + 3


def verify_large_scales():
    delta = F(1, 64)
    output = []
    for exponent in (4, 5, 8, 16, 32):
        n = 2**(4 * exponent)
        sigma = F(1, 2**(2 * exponent))
        t = F(1, 2**(exponent + 3))
        require(n * sigma**2 == 1 and t**2 == delta * sigma, "incorrect dyadic scale")
        low, high = delta - t, delta + t / 2
        width = check_parameters(n, n, delta, low, high)
        require(width == t / 2 and delta / width == 2**(exponent - 2), "bad width or weight scale")
        ratio = delta / (sigma + delta - low)
        require(2**(exponent - 4) <= ratio < 2**(exponent - 3), "low gap M scale")
        high_v = n * (high - delta)**2
        require(high_v == F(2**(2 * exponent - 8)), "high gap v scale")
        output.append({"log2_n": 4 * exponent, "M_low": exponent - 3,
                       "log2_K": exponent - 2, "v_high": int(high_v)})
    return output


def main():
    print(json.dumps({"status": "pass", "per_pair_lower_bound": str(OVERLAP),
                      "mixtures": check_actions(), "adaptive": check_adaptive_policy(),
                      "negative_controls": check_negative_controls(), "scales": verify_large_scales()},
                     separators=(",", ":")))


if __name__ == "__main__":
    main()

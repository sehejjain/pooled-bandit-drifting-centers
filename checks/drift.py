"""Exact controls for the weighted overlap at two drift bounds."""

import json
from fractions import Fraction as F
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


SPEC = spec_from_file_location("tradeoff_helpers", Path(__file__).with_name("tradeoff.py"))
HELPERS = module_from_spec(SPEC)
SPEC.loader.exec_module(HELPERS)
integrate = HELPERS.integrate
means = HELPERS.means
overlap = HELPERS.overlap
pair_polynomials = HELPERS.pair_polynomials
require = HELPERS.require

CAP = F(1, 32)
TV_BOUND = 32 * CAP**2
OVERLAP = (1 - TV_BOUND) / 4


def parameters(n, r, gap, t):
    require(0 < r <= n and (n - r) % 2 == 0, "infeasible cap")
    require(0 < gap <= CAP, "infeasible gap")
    a = gap * r / n
    require(0 < 3 * t / 2 <= a, "infeasible scale")
    tight, loose, width = a - t / 2, a + t, t / 2
    require(0 < tight - width < tight < loose - width < loose <= F(1, 2), "overlapping or inadmissible strips")
    weight = tight / (2 * width)
    require(weight >= 1 and weight / (2 * tight) == 1 / (4 * width), "weighted density inequality")
    return a, tight, loose, width, weight


def matched_intervals(center, width, shift, orientation):
    start, end = sorted((-orientation * center, -orientation * (center - width)))
    return (start, end), (start + shift, end + shift)


@cache
def check_action(n, r, gap, t, s, d):
    a, tight, loose, width, weight = parameters(n, r, gap, t)
    require(s in (-1, 1) and 0 <= d <= r and (n - d) % 2 == 0, "infeasible action")
    m = gap * d / n
    center = tight if 2 * m <= a else loose
    shift = 2 * s * m
    strip, image = matched_intervals(center, width, shift, s)
    require(-tight <= image[0] < image[1] <= tight, "translated strip leaves the tight support")

    p_poly, q_poly = (pair_polynomials(n, s * d, eta * gap) for eta in (1, -1))
    strips = [(c - width, c) for c in (tight, loose)]
    strips += [(-hi, -lo) for lo, hi in strips]
    p_strips = {interval: integrate(p_poly, *interval) for interval in strips}
    p_total = tuple(sum(values) / 4 for values in zip(*p_strips.values(), strict=True))
    q_total = integrate(q_poly, -tight, tight)
    p_strip = p_strips[strip]
    q_strip = integrate(q_poly, *image)
    require(sum(p_total) == 1, "invalid four-strip law")
    for u in (strip[0], sum(strip) / 2, strip[1]):
        p = integrate(p_poly, u, u)
        q = integrate(q_poly, u + shift, u + shift)
        require(means(n, p) == means(n, q), "conditional means do not match")
        tv = 1 - overlap(p, q)
        require(0 <= tv <= TV_BOUND, "conditional total variation")
        if d == n or d == 0:
            require(tv == 0, "pure or balanced equal-mean laws differ")

    require(all(4 * p >= b and 4 * weight * q >= c
                for p, q, b, c in zip(p_total, q_total, p_strip, q_strip, strict=True)),
            "matched submeasure exceeds its mixture")
    weighted = overlap(p_total, q_total, weight)
    require(weighted >= overlap(p_strip, q_strip) / 4 >= OVERLAP, "four-strip overlap bound")
    return p_total, q_total, weighted


def mixture_controls():
    designs = [(4, 4, CAP, F(1, 48)),  # K=1, branch equality and both endpoints
               (5, 3, CAP, F(1, 160)),  # odd parity
               (6, 4, CAP, F(1, 1024))]  # strict interior cap and larger K
    output = []
    for n, r, gap, t in designs:
        _, tight, loose, _, weight = parameters(n, r, gap, t)
        actions = [(s, d) for s in (-1, 1) for d in range(n % 2, r + 1, 2)]
        values = [check_action(n, r, gap, t, s, d)[2] for s, d in actions]
        output.append({"n": n, "r": r, "tight": str(tight), "loose": str(loose),
                       "K": str(weight), "actions": len(actions),
                       "minimum_overlap": format(float(min(values)), ".8f")})
    return output


def adaptive_control():
    n, r, gap, t = 4, 4, CAP, CAP * F(1000, 1501)
    *_, weight = parameters(n, r, gap, t)
    budget = 2
    p_total = q_total = p_error = q_error = weighted = conditional_product = F(0)
    terminal = stopped = 0
    for s in (-1, 1):
        p_first, q_first, _ = check_action(n, r, gap, t, s, r)
        for i, (p, q) in enumerate(zip(p_first, q_first, strict=True)):
            y1, y2 = divmod(i, n + 1)
            if y1 == y2:
                p_second = q_second = (F(1),)
                stopped += 1
            else:
                next_s, d = (1, 2) if y1 > y2 else (-1, r)
                p_second, q_second, _ = check_action(n, r, gap, t, next_s, d)
            for j, (a, b) in enumerate(zip(p_second, q_second, strict=True)):
                p_path, q_path = p * a / 2, q * b / 2
                path_min = min(p_path, weight**budget * q_path)
                min_product = min(p, weight * q) * min(a, weight * b) / 2
                require(path_min >= min_product, "path minima failed to compose")
                p_total += p_path
                q_total += q_path
                weighted += path_min
                conditional_product += min_product
                z1, z2 = divmod(j, n + 1)
                if s * (y1 - y2) + z1 - z2 < 0:
                    p_error += p_path
                else:
                    q_error += q_path
                terminal += 1
    require(p_total == q_total == 1, "invalid stopped transcript laws")
    require(p_error + weight**budget * q_error >= weighted >= conditional_product >= OVERLAP**budget,
            "weighted stopped risk bound")
    require(weight == F(1001, 1000) and OVERLAP**budget < weighted < 1, "degenerate adaptive overlap")
    return {"terminal": terminal, "stopped": stopped, "K": str(weight),
            "weighted_overlap": format(float(weighted), ".8f")}


def scale_count(delta, a, sigma):
    ratio = max(F(1), delta / (sigma + max(0, delta - a)))
    integer = ratio.numerator // ratio.denominator
    return integer.bit_length()


def dyadic_controls():
    a = CAP
    output = []
    for j in (1, 2, 4, 8, 16, 32):
        n = 2**(4 * j + 10)
        sigma = a / 2**(2 * j)
        t = a / 2**j
        T = a / sigma
        require(n * sigma**2 == 1 and t**2 == a * sigma and T >= 4, "invalid linked dyadic scale")
        _, tight, loose, width, weight = parameters(n, n, a, t)
        high_v = n * (a - tight)**2
        require(width == t / 2 and weight == 2**j - F(1, 2) and high_v == T / 4,
                "incorrect tight-drift rate scale")
        M = scale_count(a, a, sigma)
        require(M == 2 * j + 1 and scale_count(loose, a, sigma) == j + 1
                and scale_count(tight, a, sigma) == 2 * j, "incorrect scale counts")
        loose_q = a**2 / (sigma**2 + loose**2)
        require(0 < loose_q <= 1 and loose > a, "loose-drift exponent term")
        for delta in (F(0), tight / 2, tight, a, loose, 2 * loose, F(1, 2)):
            require(scale_count(delta, a, sigma) <= M, "a is not a scale-count maximizer")
        output.append({"log2_n": 4 * j + 10, "M_a": M, "M_tight": 2 * j,
                       "M_loose": j + 1, "K": str(weight), "v_tight": int(high_v)})
    return output


def negative_controls():
    n, r, gap, t = 4, 4, CAP, F(1, 48)
    a, tight, loose, width, _ = parameters(n, r, gap, t)
    for s in (-1, 1):
        # Applying the wrong branch at either extreme sends a strip outside the support.
        for center, shift in ((tight, 2 * s * a), (loose, F(0))):
            _, image = matched_intervals(center, width, shift, s)
            require(image[0] < -tight or image[1] > tight, "wrong branch unexpectedly matched")
    for off_grid in (1, 5):
        try:
            check_action(n, r, gap, t, 1, off_grid)
        except ValueError:
            continue
        raise ValueError("invalid action accepted")
    for invalid_t in (F(0), t + F(1, 1024)):
        try:
            parameters(n, r, gap, invalid_t)
        except ValueError:
            continue
        raise ValueError("invalid t accepted")
    return 8


def main():
    print(json.dumps({"status": "pass", "per_pair_lower_bound": str(OVERLAP),
                      "mixtures": mixture_controls(), "adaptive": adaptive_control(),
                      "dyadic_scales": dyadic_controls(), "negative_controls": negative_controls()},
                     separators=(",", ":")))


if __name__ == "__main__":
    main()

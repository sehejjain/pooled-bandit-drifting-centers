"""Exact checks of the sharpened finite comparison."""

import json
from fractions import Fraction as F
from math import comb, isqrt


def require(condition, message):
    if not condition:
        raise ValueError(message)


def convolve(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def law(probs):
    result = [F(1)]
    for p in probs:
        result = convolve(result, [1 - p, p])
    return result


def binomial(n, p):
    return [comb(n, j) * p**j * (1 - p)**(n - j) for j in range(n + 1)]


def total_variation(a, b):
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / 2


def exp_upper(x):
    term = total = F(1)
    for k in range(1, 41):
        term *= x / k
        total += term
    return 1 / total


def sqrt_lower(x):
    scale = 10**24
    return F(isqrt(x.numerator * scale**2 // x.denominator), scale)


def decimal(value, places, *, up=True):
    scale = 10**places
    scaled = value.numerator * scale
    units = -(-scaled // value.denominator) if up else scaled // value.denominator
    return f"{units // scale}.{units % scale:0{places}d}"


def smoothing_checks():
    gap = F(1, 32)
    coefficients = variations = selector_cases = 0
    for kappa in (F(15, 16), F(15, 32)):
        low, high = kappa / 2, 1 - kappa / 2
        for p in (low, (low + high) / 2, high):
            residual = (p - kappa / 2) / (1 - kappa)
            require(0 <= residual <= 1, "invalid selector decomposition")
        for n in range(2, 11):
            selector_moment = sum(w / (k + 1) for k, w in enumerate(binomial(n - 2, kappa)))
            require(selector_moment <= 1 / (kappa * (n - 1)), "selector inverse moment")
            selector_cases += 1
            for midpoint in (low + gap / 2, F(1, 2), high - gap / 2):
                for a in range(n + 1):
                    probs = [midpoint + gap / 2] * a + [midpoint - gap / 2] * (n - a)
                    mean = sum(probs) / n
                    centered = [p - mean for p in probs]
                    for b1 in set(centered):
                        products = [b * (b1 - b) for b in centered]
                        require(max(products) <= 0 and sum(abs(p) for p in products) == sum(b*b for b in centered),
                                "two-parameter derivative coefficients")
                        require(sum(abs(p) for p in products) <= n * gap**2 / 4, "variance of parameters")
                        coefficients += 1
                    tv = total_variation(law(probs), binomial(n, mean))
                    require(tv <= n * gap**2 / (2 * kappa * (n - 1)), "sharpened TV estimate")
                    variations += 1
    # With three probability levels the products need not all have the same sign.
    deviations = [F(-3, 400), F(-1, 400), F(1, 100)]
    products = [b * (deviations[0] - b) for b in deviations]
    require(sum(deviations) == 0 and min(products) < 0 < max(products), "three-level negative control")
    return coefficients, variations, selector_cases


def fair_difference_checks():
    for k in range(13):
        N = k + 2
        difference = convolve(binomial(k, F(1, 2)), [1, -2, 1])
        reference = binomial(N, F(1, 2))
        density = [F(4 * ((2*i - N)**2 - N), N*(N - 1)) for i in range(N + 1)]
        require(difference == [p * factor for p, factor in zip(reference, density, strict=True)],
                "fair-binomial second-difference density")
        require(sum(abs(x) for x in difference) <= F(8, k + 1), "fair-binomial second-difference norm")
    return 13


def distance_error(z):
    correct = min(abs(z + F(1, 2)), abs(z - F(3, 2)))
    wrong = min(abs(z - F(1, 2)), abs(z + F(3, 2)))
    denominator = correct**2 + wrong**2
    require(denominator >= F(1, 2), "distance denominator")
    return correct**2 / denominator


def moment_checks():
    delta = F(1, 32)
    cases = 0
    for n in (4, 8, 12):
        for midpoint in (F(1, 4) + delta/2, F(1, 2), F(3, 4) - delta/2):
            for b in (F(0), F(1, 8), F(1, 4), F(1, 2), F(1)):
                u = delta * (1 - b)
                # Positive sign, aligned orientation. Reflection covers its signed reversal.
                p = [midpoint + u/2 + delta/2] * (3*n//4) + [midpoint + u/2 - delta/2] * (n//4)
                q = [midpoint - u/2 + delta/2] * (n//4) + [midpoint - u/2 - delta/2] * (3*n//4)
                first, second = law(p), law(q)
                difference = convolve(first, second[::-1])
                mean = sum((i - n) * w for i, w in enumerate(difference))
                require(mean == n * delta * (F(3, 2) - b), "aligned signed mean")
                variance = sum((i - n - mean)**2 * w for i, w in enumerate(difference))
                s2 = variance / n
                fourth = sum((i - n - mean)**4 * w for i, w in enumerate(difference)) / n**2
                abs_moment = sum(abs(i - n - mean) * w for i, w in enumerate(difference))
                pos_moment = sum(max(0, i - n - mean) * w for i, w in enumerate(difference))
                require(F(1, 4) <= s2 <= F(1, 2), "variance range")
                require(fourth <= 3*s2**2 + s2/n <= 4*s2**2, "fourth moment envelope")
                require(abs_moment**2 * fourth / n >= s2**3, "interpolation inequality")
                require(2*pos_moment == abs_moment and pos_moment**2 / n >= s2/16,
                        "positive-part moment lower bound")
                error = envelope = positive = F(0)
                for i, mass in enumerate(difference):
                    z = F(i - n, n) / delta
                    y = z - F(3, 2)
                    e = distance_error(z)
                    bound = 2*y**2 - max(0, y)**2
                    require(e <= bound, "refined distance-error inequality")
                    error += mass * e
                    envelope += mass * bound
                    positive += mass * max(0, y)
                N, x = n * delta**2, n * delta**2 * b**2
                lower = max(0, sqrt_lower(s2)/4 - sqrt_lower(x) - F(1, 10**24))
                require(N * positive**2 >= lower**2, "shifted positive-part inequality")
                require(error <= envelope <= (2*x + 2*s2 - lower**2)/N, "aligned risk envelope")
                cases += 1
    return cases


def certificate():
    gap = F(1, 32)
    n = 4096
    lower = F(1, 4) - F(8, 15) * F(n, n - 1) * gap**2
    mix_cost = F(4, 5) * n * gap**2 / (F(15, 32) * (n - 1))
    require(lower > F(24947, 100000), "fixed-magnitude lower certificate")
    require(mix_cost < F(17, 10000), "interior mixed approximation allowance")
    N = F(4)
    x_edge, kink = F(1, 16), (N - 1)/2
    # For x >= 1/16, replace N by four and use convexity until the kink.
    large = max(exp_upper(x) + exp_upper(N) + min(1, (2*x + 1)/N) for x in (x_edge, kink)) / 5
    # For small x, (sqrt(N)*(2-b))^2 >= (4-1/4)^2 and
    # the positive-part quadratic minimum is alpha*beta*h^2/(alpha+beta).
    require((4 - F(1, 4))**2 >= 14, "aligned full-cap exponential margin")
    # e^{-x} <= 1-x+x^2/2 <= 1-7x/8 for x<=1/16.
    require(x_edge/2 <= F(1, 8), "small-x exponential line")
    alpha, beta, h2 = F(3, 8), F(1, 8), F(1, 32)
    minimum = alpha*beta*h2/(alpha+beta)
    require(minimum == F(3, 1024) and alpha*h2 >= minimum, "positive-part quadratic minimum")
    small = (F(5, 4) + exp_upper(F(14)) - minimum)/5
    upper = max(large, small)
    require(upper < F(24942, 100000) < lower, "strict sharpened finite separation")
    return {"pure_upper_up": decimal(upper, 9), "small_x_up": decimal(small, 9),
            "large_x_up": decimal(large, 9), "fixed_lower_down": decimal(lower, 9, up=False),
            "mixed_allowance_up": decimal(mix_cost, 9)}


def full_prior():
    n, gap = 96, F(1, 32)
    central = binomial(n, F(1, 2))
    p, q = binomial(n, F(1, 2) + gap), binomial(n, F(1, 2) - gap)
    error = sum((central[i]*central[j] + min(a*b, p[j]*q[i]))/4
                for i, a in enumerate(p) for j, b in enumerate(q))
    combined = binomial(2*n, F(1, 2) + gap)
    sign_error = sum(combined[:n]) + combined[n]/2
    require(error == F(1, 4) + sign_error/2 > F(1, 4), "exact full-cap prior error")
    return decimal(error, 8)


def pair_slots(n, d, orientation, sign, u, gap):
    slots = []
    for slot in (1, -1):
        center = (1 + slot*u)/2
        imbalance = slot*orientation*d
        first = binomial((n + imbalance)//2, center + sign*gap/2)
        second = binomial((n - imbalance)//2, center - sign*gap/2)
        slots.append(convolve(first, second))
    return slots


def pair_array(slots):
    return [p*q for p in slots[0] for q in slots[1]]


def pair_prior(n, d, orientation, gap):
    m = gap*d/n
    epsilon = n*gap**2/(2*F(15, 16)*(n - 1))
    # Match the component in which the discrepancy cancels the signal.
    plus = pair_slots(n, d, orientation, 1, -orientation*m, gap)
    minus = pair_slots(n, d, orientation, -1, orientation*m, gap)
    for a, b in zip(plus, minus, strict=True):
        p = sum(i*mass for i, mass in enumerate(a))/n
        q = sum(i*mass for i, mass in enumerate(b))/n
        require(p == q, "prescribed-prior matched means")
        proxy = binomial(n, p)
        require(total_variation(a, proxy) <= epsilon and total_variation(b, proxy) <= epsilon,
                "matched component binomial approximation")
    require(total_variation(pair_array(plus), pair_array(minus)) <= 4*epsilon,
            "four replacement allowance")
    mixtures = []
    for sign in (1, -1):
        left = pair_array(pair_slots(n, d, orientation, sign, -m, gap))
        right = pair_array(pair_slots(n, d, orientation, sign, m, gap))
        mixture = [(a + b)/2 for a, b in zip(left, right, strict=True)]
        require(sum(mixture) == 1, "mixture normalization")
        mixtures.append(mixture)
    common = sum(min(a, b) for a, b in zip(*mixtures, strict=True))
    require(common >= F(1, 2) - 2*epsilon, "single-pair overlap")
    return mixtures, common


def schedule_certificate():
    gap, n = F(1, 32), 4096
    epsilon = n*gap**2/(2*F(15, 16)*(n - 1))
    overlap = F(1, 2) - 2*epsilon
    conservative = F(49894, 100000)
    require(overlap > conservative and conservative**2/2 > F(12447, 100000),
            "sharpened prescribed-schedule certificate")
    return {"schedule_overlap_down": decimal(overlap, 9, up=False),
            "two_pair_lower_down": decimal(conservative**2/2, 9, up=False)}


def stopped_schedule():
    n, gap = 4, F(1, 32)
    first_magnitude, second_magnitude = 4, 2
    second = {s: pair_prior(n, second_magnitude, s, gap) for s in (-1, 1)}
    common_sum = product_sum = risk_sum = plus_sum = minus_sum = F(0)
    leaves = stopped = 0
    for s in (-1, 1):
        (p_first, q_first), first_common = pair_prior(n, first_magnitude, s, gap)
        tape_product = F(0)
        for i, (a, b) in enumerate(zip(p_first, q_first, strict=True)):
            y1, y2 = divmod(i, n + 1)
            if y1 == y2:
                p_second = q_second = [F(1)]
                s2 = 1
                stopped += 1
            else:
                s2 = 1 if y1 > y2 else -1
                (p_second, q_second), _ = second[s2]
            for j, (p, q) in enumerate(zip(p_second, q_second, strict=True)):
                left, right = a*p/2, b*q/2
                common = min(left, right)
                product = min(a, b)*min(p, q)/2
                require(common >= product, "transcript minimum product")
                common_sum += common
                product_sum += product
                tape_product += 2*product
                plus_sum += left
                minus_sum += right
                z1, z2 = divmod(j, n + 1)
                risk_sum += (left if s*(y1-y2) + s2*(z1-z2) < 0 else right)/2
                leaves += 1
        require(tape_product >= first_common*min(entry[1] for entry in second.values()),
                "fixed-tape product lower bound")
    require(plus_sum == minus_sum == 1 and risk_sum >= common_sum/2 >= product_sum/2,
            "stopped transcript normalization or testing bound")
    # The second pair requires its own prior. Reusing the first magnitude's
    # matching discrepancy would leave the signed means unequal.
    first_m = gap*first_magnitude/n
    plus = pair_slots(n, second_magnitude, 1, 1, -first_m, gap)[0]
    minus = pair_slots(n, second_magnitude, 1, -1, first_m, gap)[0]
    require(sum(i*p for i, p in enumerate(plus)) != sum(i*p for i, p in enumerate(minus)),
            "wrong scheduled-magnitude prior control")
    return {"schedule_terminal_histories": leaves, "schedule_stopped_histories": stopped,
            "schedule_exact_overlap_down": decimal(common_sum, 9, up=False)}


def main():
    coefficients, variations, selectors = smoothing_checks()
    print(json.dumps({"status": "pass", "coefficient_checks": coefficients, "TV_checks": variations,
                      "selector_checks": selectors, "fair_difference_checks": fair_difference_checks(),
                      "moment_cases": moment_checks(),
                      "negative_controls": 2, "full_prior_error_up": full_prior(), **certificate(),
                      **schedule_certificate(), **stopped_schedule()},
                     separators=(",", ":")))


if __name__ == "__main__":
    main()

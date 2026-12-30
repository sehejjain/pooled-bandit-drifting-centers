"""Exact count-law and information checks in the proportional rare interval."""

import json
from fractions import Fraction as F
from math import comb, isqrt


def require(condition, message):
    if not condition:
        raise ValueError(message)


def convolve(left, right):
    result = [F(0)] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b
    return result


def law(probs):
    result = [F(1)]
    for p in probs:
        result = convolve(result, [1 - p, p])
    return result


def difference(values, order=1):
    for _ in range(order):
        values = convolve(values, [-1, 1])
    return values


def without(values, *indices):
    return [value for i, value in enumerate(values) if i not in indices]


def norm_square(vector, pmf):
    return sum(a**2 / p for a, p in zip(vector, pmf, strict=True))


def sum_vectors(vectors, length):
    result = [F(0)] * length
    for vector in vectors:
        result = [x + y for x, y in zip(result, vector, strict=True)]
    return result


def affine_bits(n, d, gap, t):
    common = (n - d) // 2
    return [-gap / 2] * common + [gap / 2] * common + [t] * d


def verify_reference():
    cases = edge_scores = 0
    for tau in (F(1), F(1, 2), F(1, 128), F(1, 65536)):
        p0 = tau / 2
        for k in range(13):
            score = difference(law([p0] * k), 2)
            pmf = law([p0] * (k + 2))
            exact = 2 / ((k + 1) * (k + 2) * p0**2 * (1 - p0)**2)
            require(norm_square(score, pmf) == exact, "reference score identity")
            weights = law([F(1, 4)] * k)
            moment = sum(w / ((j + 1) * (j + 2)) for j, w in enumerate(weights))
            require(moment <= F(16, (k + 1) * (k + 2)), "selector inverse moment bound")
            cases += 1
        for p in (tau / 8, tau / 2, 7 * tau / 8):
            residual = (p - p0 / 4) / F(3, 4)
            require(0 <= residual <= 1, "invalid fair-selector residual")
        for n in range(2, 8):
            levels = (tau / 8, tau / 2, 7 * tau / 8)
            probs = [levels[i % 3] for i in range(n)]
            pmf = law(probs)
            for i in range(n):
                for j in range(i + 1, n):
                    score = difference(law(without(probs, i, j)), 2)
                    require(norm_square(score, pmf) <= F(8192) / (tau**2 * n * (n - 1)),
                            "second-difference bound at probability-range edges")
                    edge_scores += 1
    return cases, edge_scores


def verify_conditional():
    cases = second_checks = sign_controls = 0
    for tau in (F(1), F(1, 4), F(1, 128), F(1, 65536)):
        gap = tau / 32
        for n in range(1, 8):
            for d in range(n % 2, n + 1, 2):
                for mu in (tau / 4, tau / 2, 3 * tau / 4):
                    for t in (-gap / 2, F(0), gap / 2):
                        probs = [mu + shift for shift in affine_bits(n, d, gap, t)]
                        pmf = law(probs)
                        require(sum(pmf) == 1 and law([1 - p for p in probs]) == pmf[::-1], "complement count law")
                        mu_derivative = sum_vectors((difference(law(without(probs, i))) for i in range(n)), n + 1)
                        require(norm_square(mu_derivative, pmf) <= 64 * n / tau, "conditional common score bound")
                        if d:
                            j = n - 1
                            one = difference(law(without(probs, j)))
                            t_derivative = sum_vectors((difference(law(without(probs, i)))
                                                        for i in range(n - d, n)), n + 1)
                            require(t_derivative == [d * x for x in one], "changing-bit score identity")
                            terms = []
                            for i in range(n - 1):
                                second = difference(law(without(probs, i, j)), 2)
                                require(norm_square(second, pmf) <= F(8192) / (tau**2 * n * (n - 1)),
                                        "conditional second-difference bound")
                                terms.append([(probs[i] - probs[j]) * value for value in second])
                                second_checks += 1
                            remainder = sum_vectors(terms, n + 1)
                            require([n * value for value in one] == [a + b for a, b in zip(mu_derivative, remainder, strict=True)],
                                    "decomposition sign or scale")
                            require(norm_square(remainder, pmf) <= 8, "remainder norm bound")
                            if any(remainder):
                                require([n * value for value in one] != [a - b for a, b in zip(mu_derivative, remainder, strict=True)],
                                        "wrong-sign negative control")
                                sign_controls += 1
                        else:
                            require(law(probs) == law([mu + shift for shift in affine_bits(n, d, gap, -t)]),
                                    "balanced count depends on path parameter")
                        if t in (-gap / 2, gap / 2):
                            a, b = (n + d) // 2, (n - d) // 2
                            sign = 1 if t > 0 else -1
                            actual = convolve(law([mu + sign * gap / 2] * a), law([mu - sign * gap / 2] * b))
                            require(actual == pmf, "actual signed orientation count law")
                        cases += 1
    return cases, second_checks, sign_controls


def integrated_law(tau, delta, shifts):
    """Expand in the latent X, then integrate using Beta(3,3) moments."""
    rows = [[F(1)]]
    for shift in shifts:
        intercept = (tau - delta) / 2 + shift
        updated = [[F(0)] * (len(rows) + 1) for _ in range(len(rows) + 1)]
        for y, row in enumerate(rows):
            for k, term in enumerate(row):
                updated[y][k] += (1 - intercept) * term
                updated[y][k + 1] -= delta * term
                updated[y + 1][k] += intercept * term
                updated[y + 1][k + 1] += delta * term
        rows = updated
    return [sum(a * F(60, (k + 3) * (k + 4) * (k + 5)) for k, a in enumerate(row)) for row in rows]


def affinity_lower(p, q):
    scale = 10**36
    return F(sum(isqrt((a * b).numerator * scale**2 // (a * b).denominator)
                 for a, b in zip(p, q, strict=True)), scale)


def verify_mixtures():
    cases = losses = 0
    for tau in (F(1), F(1, 64), F(1, 65536)):
        gap = tau / 32
        for delta in (F(0), tau / 8, tau / 2):
            for n in (1, 2, 3, 6):
                for d in range(n % 2, n + 1, 2):
                    for t in (-gap / 2, F(0), gap / 2):
                        shifts = affine_bits(n, d, gap, t)
                        pmf = integrated_law(tau, delta, shifts)
                        require(sum(pmf) == 1 and min(pmf) > 0, "integrated count law")
                        reflected = integrated_law(2 - tau, -delta, [-shift for shift in shifts])
                        require(reflected == pmf[::-1], "reflected integrated count law")
                        mu_score = sum_vectors((difference(integrated_law(tau, delta, without(shifts, i)))
                                                for i in range(n)), n + 1)
                        t_score = sum_vectors((difference(integrated_law(tau, delta, without(shifts, i)))
                                               for i in range(n - d, n)), n + 1)
                        mu_info = norm_square(mu_score, pmf)
                        t_info = norm_square(t_score, pmf)
                        require(mu_info <= 64 * n / tau and t_info <= 120 * d**2 / (n * tau),
                                "integrated sample information bound")
                        if delta:
                            require(mu_info <= 40 / delta**2 and t_info <= 64 * d**2 / (n**2 * delta**2),
                                    "integrated prior information bound")
                        cases += 1
                    plus = integrated_law(tau, delta, affine_bits(n, d, gap, gap / 2))
                    minus = integrated_law(tau, delta, affine_bits(n, d, gap, -gap / 2))
                    if d == 0:
                        require(plus == minus, "balanced integrated signs differ")
                    else:
                        loss = 1 - affinity_lower(plus, minus)
                        A = gap**2 * d**2
                        require(loss <= 15 * A / (n * tau), "sample affinity bound")
                        if delta:
                            require(loss <= 8 * A / (n**2 * delta**2), "prior affinity bound")
                    losses += 1
    # Beta(3,3) score is 2(1-2x)/(x(1-x)). Weighting its square
    # by the density gives 120 times the integral of (1-2x)^2.
    require(120 * (1 - 2 + F(4, 3)) == 40, "Beta location information")
    # (8+2 sqrt(2))^2 <= 120 and (sqrt(40)+sqrt(2))^2 <= 64.
    require(32**2 * 2 <= (120 - 72)**2 and 4 * 80 <= (64 - 42)**2,
            "squared information constants")
    return cases, losses


def main():
    conditional, second, wrong_sign = verify_conditional()
    mixtures, losses = verify_mixtures()
    reference, edge_scores = verify_reference()
    print(json.dumps({"status": "pass", "reference_checks": reference, "edge_score_checks": edge_scores,
                      "conditional_checks": conditional, "second_difference_checks": second,
                      "wrong_sign_controls": wrong_sign, "mixture_information_checks": mixtures,
                      "mixture_affinity_checks": losses}, separators=(",", ":")))


if __name__ == "__main__":
    main()

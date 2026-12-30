"""Rational certificate for separation at every positive pair budget."""

import json
from fractions import Fraction as F
from itertools import product


FULL = F(128)
HALF = F(15, 4)
NOISE = F(1, 6)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def multiplier(z, full):
    """Return exp(S) for the observed signed contrast in drift units."""
    sign = (z > 0) - (z < 0)
    if full:
        return FULL**sign if abs(z) > NOISE else F(1)
    exponent = sign if abs(z) > 1 else -sign
    return HALF**exponent


def correct_half(lo, hi):
    # The noise event is open; envelope extrema themselves cannot occur.
    return (-1 <= lo and hi <= 0) or lo >= 1


def continuum():
    checks = 0
    for left, right in ((F(0), F(1, 3)), (F(1, 3), F(1))):
        lower_region = left == 0
        for magnitude, favorable in product(("full", "half"), (False, True)):
            full = magnitude == "full"
            signal = F(1) if full else F(1, 2)
            coeff = 1 if favorable else -1
            means = [signal + coeff*(1-b) for b in (left,right)]
            lo, hi = min(means)-NOISE, max(means)+NOISE
            if full and (favorable or not lower_region):
                require(lo >= NOISE, "full score not uniformly correct")
            elif full:
                require(lo >= -NOISE, "full adverse branch can be confidently wrong")
            elif lower_region:
                require(correct_half(lo, hi), "half score not uniformly correct")
            # Above the breakpoint half scores are bounded by HALF.
            for sign in (-1, 1):
                for endpoint in (left, right):
                    mean = signal + coeff*(1-endpoint)
                    for perturbation in (-F(99,100)*NOISE, F(0), F(99,100)*NOISE):
                        value = multiplier(sign*(mean+perturbation), full)**(-sign)
                        bound = (1/FULL if full and (favorable or not lower_region) else
                                 F(1) if full else 1/HALF if lower_region else HALF)
                        require(value <= bound, "signed score multiplier exceeds envelope")
                        checks += 1
    # If closed noise intervals were used with the low-region guarantee,
    # at b=1/3 the adverse half score could tie at zero and the favorable
    # half score could be wrongly reversed at one.
    require(multiplier(-NOISE+NOISE, False) == 1, "zero tie control failed")
    require(multiplier(F(7,6)-NOISE, False) == 1/HALF, "cutoff equality control failed")
    # Eliminating the full abstention can make an adverse orientation
    # wrong even on the strict noise event at b=0.
    observation = -NOISE/2
    require(multiplier(observation, True) == 1 and observation < 0,
            "no-abstention control missed adverse sign")
    return checks


def exp_minus_upper(x):
    require(x > 0, "positive exponent required")
    term = total = F(1)
    for index in range(1, 61):
        term *= x / index
        total += term
    return 1 / total


def moment():
    lower_region = F(7,16)*(1+1/FULL) + F(1,8)/HALF
    upper_region = F(7,8)/FULL + F(1,8)*HALF
    good = max(lower_region, upper_region)
    # On the complement of the strict noise event the score factor is
    # at most 128, and the inclusive Hoeffding tail is at most 2e^(-N/36).
    bad = 2*FULL*exp_minus_upper(F(400,36))
    require(good + bad < F(12,25) < F(31,64), "moment separation failed")
    return {"good_ppm": -(-good*10**6//1),
            "total_ppm": -(-(good+bad)*10**6//1)}


def logistic():
    choices = (1/FULL, F(1), FULL, 1/HALF, HALF)
    checked = 0
    for budget in range(1,5):
        for values in product(choices, repeat=budget):
            weight = F(1)
            for factor in values:
                weight *= factor
            p_plus = weight**2/(1+weight**2)
            require(0 < p_plus < 1 and p_plus + 1/(1+weight**2) == 1,
                    "logistic decision is not normalized")
            for sign in (-1,1):
                error = 1-p_plus if sign == 1 else p_plus
                require(error <= weight**(-sign)/2, "logistic pointwise bound failed")
                checked += 1
    return checked


def parameters():
    n = r = 409600
    gap = delta = F(1,32)
    require(delta == gap*r/n and n*delta**2 == 400, "cancellation premise failed")
    require(n % 2 == 0 and r % 4 == 0, "parity premise failed")
    for d in (r,r//2):
        require(0 <= d <= n and (n-d)%2 == 0, "infeasible action")
    require((1-32*gap**2)/2 == F(31,64), "prescribed comparator mismatch")
    return n


if __name__ == "__main__":
    print(json.dumps({"reference_n": parameters(), "signed_checks": continuum(),
                      "moment": moment(), "logistic_checks": logistic(),
                      "closed_noise_negative_control": True,
                      "no_abstention_negative_control": True},
                     sort_keys=True, separators=(",", ":")))

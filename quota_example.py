"""Compute the mixed quotas and recommendation using exact arithmetic.

The cost polynomials come from the checked output of checks/polynomial.py.
The functions take an explicit private draw and return a probability.
"""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def coefficients():
    base = Path(__file__).resolve().parent
    data = (base / "expected/polynomial.json").read_bytes()
    expected = (base / "checks/EXPECTED.sha256").read_text(encoding="utf-8")
    if f"{sha256(data).hexdigest()}  polynomial.json" not in expected.splitlines():
        raise ValueError("Unverified polynomial coefficients")
    return json.loads(data)["rows"]


def validate(n, r, delta):
    if type(n) is not int or type(r) is not int or not 0 < r <= n or n % 2 or r % 4:
        raise ValueError("Need even n and positive r divisible by four, r <= n")
    if not isinstance(delta, Fraction) or not 0 < delta <= Fraction(r, 32 * n):
        raise ValueError("Use exact delta with implied gap n*delta/r in (0,1/32]")
    if n * delta**2 < 8:
        raise ValueError("This rule requires n*delta^2 >= 8")


def allocate(n, r, delta, ticket):
    """Use one fresh independent uniform ticket in 0..11 per pair.

    Return signed imbalance in slot one and the two A quotas. Each B
    quota is the remaining space in its slot. Decide before seeing counts.
    """
    validate(n, r, delta)
    if type(ticket) is not int or not 0 <= ticket < 12:
        raise ValueError("Invalid ticket")
    d = r if ticket < 10 else r // 2
    signed = -d if ticket % 2 else d
    return signed, (n + signed) // 2, (n - signed) // 2


def cost(row, x):
    value = Fraction()
    for coefficient in reversed(row):
        value = value * x + coefficient
    return value / 100000


def probability_a(n, r, delta, pairs):
    """Probability of A for a nonempty list of (signed imbalance, Y1, Y2).

    Assumes cancellation at the nominal gap n*delta/r. To implement
    the randomized decision, sample once with this probability after
    collecting all B pairs. Thresholding the probability is a different rule.
    """
    validate(n, r, delta)
    if not pairs:
        raise ValueError("At least one pair is required")
    rows = coefficients()
    plus = minus = Fraction(1)
    for signed, y1, y2 in pairs:
        if type(signed) is not int or abs(signed) not in (r, r // 2):
            raise ValueError("Unexpected imbalance")
        if any(type(y) is not int or not 0 <= y <= n for y in (y1, y2)):
            raise ValueError("Invalid count")
        omega = Fraction(abs(signed), r)
        row = rows[0 if omega == 1 else 1]
        z = (1 if signed > 0 else -1) * (y1 - y2) / (n * delta)
        plus *= cost(row, z - omega)
        minus *= cost(row, -z - omega)
    return minus / (plus + minus)


def check(condition):
    if not condition:
        raise ValueError("The decision differs from the worked example")


def main():
    n, r, delta = 32768, 16384, Fraction(1, 64)
    private, prescribed = Fraction(483, 1000), Fraction(49894, 100000)
    check(n * delta**2 == 8 and n * delta / r == Fraction(1, 32))
    check(private**2 / 2 < Fraction("0.116645"))
    check(prescribed**2 / 2 > Fraction("0.12447"))
    check((private / prescribed)**22 < Fraction(1, 2))
    check(private**4 / 2 < Fraction("0.02722") < Fraction("0.03")
          < Fraction("0.03098") < prescribed**4 / 2)
    check(2 * n == 65536)
    print("PASS 3% target at four pairs and comparisons at two and 22 pairs")
    actions = [allocate(n, r, delta, x) for x in range(12)]
    check([sum(s == d for s, _, _ in actions) for d in (r, -r, r//2, -r//2)]
          == [5, 5, 1, 1])
    check(all(a + b == n and a - b == signed and 4 * min(a, b) >= n
              for signed, a, b in actions))
    check(actions[0] == (16384, 24576, 8192))
    check(actions[10] == (8192, 20480, 12288))
    gap = n * delta / r
    full, half = [(signed, n * Fraction(63, 128) + signed * gap / 2,
                   n * Fraction(65, 128) - signed * gap / 2)
                  for signed, _, _ in (actions[0], actions[10])]
    check(full == (r, 16384, 16384) and half == (r//2, 16256, 16512))
    full, half = [tuple(map(int, row)) for row in (full, half)]
    observed = [probability_a(n, r, delta, [row]) for row in (full, half)]
    x = Fraction(241963, 283778)
    check(observed == [Fraction(1, 2), x])
    check(cost(coefficients()[1], -1) == Fraction(41815, 100000))
    check(cost(coefficients()[1], 0) == Fraction(241963, 100000))
    check(probability_a(n, r, delta, [full, half]) == x)
    check(probability_a(n, r, delta, [half, half]) == x*x / (x*x + (1-x)**2))
    check(probability_a(n, r, delta, [(-8192, 16512, 16256)]) == x)
    check(probability_a(n, r, delta, [(8192, 16512, 16256)]) == 1-x)
    check(probability_a(8192, 8192, Fraction(1, 32), [(8192, 0, 0)]) == Fraction(1, 2))
    for row, p in zip((full, half), observed, strict=True):
        print(f"{row}    P(A) = {p} = {float(p):.4f}")
    print("PASS exact quotas, cost products, tie, orientation and reflection")


if __name__ == "__main__":
    main()

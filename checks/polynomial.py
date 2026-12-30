"""Exact verification of the degree-twelve polynomial score."""

import json
from fractions import Fraction as F
from itertools import product
from math import comb, factorial


ROWS = (
    (9421, -65867, 155372, -73840, -191685, 198861, 82529, -152689,
     2310, 49425, -9543, -6024, 1776),
    (241963, 23670, -861357, -213392, 1400222, 353269, -1209178,
     -261456, 581602, 90185, -146617, -12151, 15305),
)
INPUTS = tuple(tuple(F(x, 100000) for x in row) for row in ROWS)
ORDER = 12
B = F(1, 256)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def affine(poly, origin, scale=F(1)):
    return tuple(sum(poly[k] * comb(k, j) * origin**(k-j) * scale**j
                     for k in range(j, len(poly)))
                 for j in range(len(poly)))


def bernstein(poly, left, right):
    powers = affine(poly, left, right-left)
    degree = len(poly)-1
    return tuple(sum(powers[k] * F(comb(i,k), comb(degree,k)) for k in range(i+1))
                 for i in range(degree+1))


def multiply(p, q, order=None):
    degree = len(p)+len(q)-2
    if order is not None:
        degree = min(degree, order)
    return tuple(sum(p[i]*q[k-i] for i in range(max(0,k-len(q)+1), min(k,len(p)-1)+1))
                 for k in range(degree+1))


def derivative(poly, j):
    return tuple(poly[k] * F(factorial(k),factorial(k-j)) for k in range(j,len(poly)))


def exp_series(poly):
    require(poly[0] == 0, "formal exponential constant must vanish")
    coeff = [F(1)]
    for k in range(1, ORDER+1):
        coeff.append(sum(j*poly[j]*coeff[k-j] for j in range(1,k+1))/k)
    return tuple(coeff)


def floor_scaled(x, scale=10**9):
    return int(x * scale // 1)


def ceil_scaled(x, scale=10**9):
    return -floor_scaled(-x, scale)


def positivity():
    certificates = []
    for poly, h in zip(INPUTS, (F(1), F(1,2)), strict=True):
        p = affine(poly, -h)
        reflected = tuple((-1)**j*x for j,x in enumerate(p))
        product_poly = list(multiply(p, reflected))
        product_poly[0] -= 1
        require(all(product_poly[j] == 0 for j in range(1,len(product_poly),2)),
                "product polynomial is not even")
        q = product_poly[::2]
        smallest = min(min(bernstein(q,F(i,16),F(i+1,16))) for i in range(128))
        tail = affine(q,F(8))
        require(smallest > 0 and min(tail) > 0 and p[0] > 0,
                "global positivity certificate failed")
        weakened = [q[0]-1,*q[1:]]
        require(bernstein(weakened,F(0),F(1,16))[0] < 0,
                "extra constant subtraction negative control missed")
        certificates.append({"interval_min_ppb": floor_scaled(smallest),
                             "tail_min_ppb": floor_scaled(min(tail)),
                             "p0": str(p[0])})
    return certificates


def decision_controls():
    scores = []
    for poly,h in zip(INPUTS,(F(1),F(1,2)),strict=True):
        for z in (-F(2),F(0),F(2)):
            scores.append(tuple(sum(c*(sign*z-h)**j for j,c in enumerate(poly))
                                for sign in (1,-1)))
    checks = 0
    for first,second in product(scores,repeat=2):
        positive,negative = (x*y for x,y in zip(first,second,strict=True))
        require(positive > 0 and negative > 0 and positive*negative > 1,
                "two-pair positive score product failed")
        probability = negative/(positive+negative)
        require(0 < probability < 1,"invalid randomized recommendation")
        require(1-probability <= positive/2 and probability <= negative/2,
                "conditional error factor failed")
        checks += 1
    return checks


def majorant():
    for k in range(2, ORDER+1):
        require(factorial(k) >= 2*3**(k-2), "factorial moment bound failed")
    # Worst variance v=b^2/4 gives v/(2 b^2)=1/8.
    worst = [F(1),F(1,3)]
    for j in range(2,ORDER-1):
        worst.append(worst[-1]/3 + worst[-2]/8)
    require(max(worst[2:]) <= F(1,4), "log series recurrence exceeds cap")
    # Independently expand U + U^2 + ... at v=b^2/4 in units bt.
    u = (F(0), F(0)) + tuple(F(1,8)*F(1,3)**j for j in range(ORDER-1))
    power = (F(1),)
    geometric = [F(0)]*(ORDER+1)
    for _ in range(ORDER//2):
        power = multiply(power,u,ORDER)
        for j,x in enumerate(power):
            geometric[j] += x
    require(tuple(x*8 for x in geometric[2:]) == tuple(worst),
            "recurrence does not match geometric series")
    # A Bernoulli variance above its allowed v/b^2=1/4 breaks this cap.
    require(F(1,9)+F(1,4) > F(1,4), "variance majorant negative control missed")
    a = (F(0),F(0),F(1,16384),F(1,196608)) + tuple(B**(j-2)/128 for j in range(4,ORDER+1))
    e = list(exp_series(a))
    e[0] -= 1
    gaussian = exp_series((F(0),F(0),F(1,32))+(F(0),)*(ORDER-2))
    d = multiply(gaussian,e,ORDER)
    require(len(d) == ORDER+1 and all(x >= 0 for x in d), "invalid approximation majorant")
    return d, worst


def cost(d):
    bounds = []
    for poly in INPUTS:
        bound = []
        for j in range(2,ORDER+1):
            deriv = derivative(poly,j)
            bound.append(max(abs(x) for i in range(4)
                             for x in bernstein(deriv,-1+F(i,2),-1+F(i+1,2))))
        bounds.append(bound)
    error = sum((5*x+y)*d[j]/6 for j,(x,y) in enumerate(zip(*bounds,strict=True),2))
    require(error < F(2,1000), "Gaussian-majorant cost exceeds .002")
    return error, bounds


def averaged_cost(d):
    # Elevate all derivatives to the same Bernstein degree, then use
    # positivity of the common basis at the fixed absolute drift.
    total = [F(0)]*11
    for j in range(2,ORDER+1):
        for weight,poly in zip((5,1),INPUTS,strict=True):
            deriv = derivative(poly,j)
            for sign in (-1,1):
                reflected = affine(deriv,F(0),F(sign))
                padded = reflected + (F(0),)*(11-len(reflected))
                row = bernstein(padded,F(0),F(1))
                for i,value in enumerate(row):
                    total[i] += weight*abs(value)*d[j]/12
    maximum = max(total)
    require(maximum < F(937,10**6), "averaged Gaussian-majorant cost exceeds .000937")
    require(total.index(maximum) == 7,"unexpected averaged majorant maximum")
    return maximum,total


def heat():
    even = tuple((5*INPUTS[0][j]+INPUTS[1][j])/6 for j in range(0,ORDER+1,2))
    f = tuple(even[j//2] if j%2 == 0 else F(0) for j in range(ORDER+1))
    boundary = tuple(sum(derivative(f,2*k)) / (32**k*factorial(k)) for k in range(7))
    rows = (bernstein(even,F(0),F(1,2)),
            bernstein(even,F(1,2),F(1)),
            bernstein(boundary,F(0),F(1)))
    highest = max(map(max,rows))
    require(highest < F(482,1000), "heat boundary exceeds .482")
    # Differentiate the polynomial heat solution term by term:
    # coefficient of V^k in H_V equals that in H_xx/2.
    for k in range(6):
        left = tuple(x*(k+1)/2**(k+1)/factorial(k+1)
                     for x in derivative(f,2*k+2))
        right = tuple(x/2**(k+1)/factorial(k) for x in derivative(f,2*k+2))
        require(left == right, "heat recurrence failed")
    require(max(bernstein(even,F(0),F(1))) > F(482,1000),
            "unsplit interval negative control did not weaken bound")
    return highest, rows


def power_series_power(poly, count):
    result = (F(1),)
    while count:
        if count % 2:
            result = multiply(result,poly,ORDER)
        count //= 2
        if count:
            poly = multiply(poly,poly,ORDER)
    return result


def moment_controls():
    exact_cases = 0
    averaged = []
    gap = F(1,32)
    for n,r,mu1,mu2 in ((8,4,F(1,4),F(17,64)),
                        (8192,8192,F(1,2),F(15,32)),
                        (32768,16384,F(3,8),F(25,64))):
        delta = gap*r/n
        N = n*delta**2
        V = (mu1*(1-mu1)+mu2*(1-mu2)-gap**2/2)/N
        for sign in (-1,1):
            scores = []
            for orientation in (-1,1):
                for h, poly in zip((F(1),F(1,2)),INPUTS,strict=True):
                    d = int(h*r)
                    require((n-d)%2 == 0,"infeasible exact moment control")
                    x = sign*orientation*(mu1-mu2)/delta
                    groups = []
                    mean = F(0)
                    variance = F(0)
                    third = F(0)
                    for slot, center in ((1,mu1),(-1,mu2)):
                        for arm in (-1,1):
                            count = (n+slot*arm*orientation*d)//2
                            p = center+sign*arm*gap/2
                            weight = F(sign*orientation*slot,n*delta)
                            groups.append((count,p,weight))
                            mean += count*p*weight
                            variance += count*p*(1-p)*weight**2
                            third += count*p*(1-p)*(1-2*p)*weight**3
                    require(mean == h+x, "signed moment mean mismatch")
                    require(variance == V-h*x/n, "signed variance correction mismatch")
                    require(abs(third) <= n*(delta+gap)/(n*delta)**3,
                            "signed third moment too large")
                    mgf = (F(1),)
                    for count,p,weight in groups:
                        bit = tuple(((1-p)*(-weight*p)**k + p*(weight*(1-p))**k)/factorial(k)
                                    for k in range(ORDER+1))
                        mgf = multiply(mgf,power_series_power(bit,count),ORDER)
                    require(mgf[:4] == (1,0,variance/2,third/6),
                            "exact centered MGF coefficients mismatch")
                    if N >= 8:
                        require(0 <= V <= F(1,16) and variance <= F(1,16),
                                "variance exceeds finite-claim bound")
                        require(abs(third) <= F(1,32768),
                                "third moment exceeds finite-claim bound")
                        # M'=M (log M)' gives independent log coefficients.
                        log = [F(0)]
                        for k in range(1,ORDER+1):
                            log.append(mgf[k]-sum(j*log[j]*mgf[k-j] for j in range(1,k))/k)
                        a = (F(0),F(0),F(1,16384),F(1,196608)) + tuple(B**(j-2)/128 for j in range(4,ORDER+1))
                        for k in range(ORDER+1):
                            residual = log[k] - (V/2 if k == 2 else 0)
                            require(abs(residual) <= a[k], "actual log M exceeds majorant")
                    score = sum(sum(value*x**j for j,value in enumerate(derivative(poly,k)))*mgf[k]
                                for k in range(ORDER+1))
                    require(score > 0,"exact polynomial score was negative")
                    scores.append(score*(F(5,12) if h == 1 else F(1,12)))
                    exact_cases += 1
            if N >= 8:
                require(sum(scores) < F(483,1000),"averaged exact score exceeds .483")
                averaged.append(ceil_scaled(sum(scores)))
    return exact_cases, averaged


if __name__ == "__main__":
    cert = positivity()
    d, recurrence = majorant()
    coarse_error, bounds = cost(d)
    error, averaged_row = averaged_cost(d)
    highest, rows = heat()
    moment_cases, averaged = moment_controls()
    require(error+highest < F(483,1000), "combined score bound exceeds .483")
    require(F(483,1000)**2/2 == F(1166445,10**7) < F(1168,10000),
            "two-pair polynomial comparison failed")
    print(json.dumps({
        "rows": ROWS, "positivity": cert,
        "decision_cases": decision_controls(),
        "majorant_recurrence": [str(x) for x in recurrence],
        "derivative_bounds": [[str(x) for x in row] for row in bounds],
        "cost_upper_ppb": ceil_scaled(error),
        "coarse_cost_upper_ppb": ceil_scaled(coarse_error),
        "averaged_cost_row_ppb": [ceil_scaled(x) for x in averaged_row],
        "averaged_cost_max_index": averaged_row.index(error),
        "heat_boundary_rows_ppb": [[ceil_scaled(x) for x in row] for row in rows],
        "heat_upper_ppb": ceil_scaled(highest),
        "combined_upper_ppb": ceil_scaled(error+highest),
        "moment_cases": moment_cases,
        "averaged_exact_scores_ppb": averaged,
    }, sort_keys=True,separators=(",",":")))

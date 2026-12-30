# Pooled Bernoulli counts

Reproduce the calculations for *Best-arm identification from pooled counts with imperfect matching*. Each experiment uses synthetic parameters and two treatments. The paired designs reveal one success count per cohort.

## Run

Use Python 3.11 or later on macOS or Linux. Everything runs locally with the standard library. From the repository root run

```sh
python3 -I -B checks/verify.py
python3 -I -B quota_example.py
```

The first command recomputes 17 JSON results and compares their SHA-256 digests with [the reference values](checks/EXPECTED.sha256). It also compares the full output of [the polynomial calculation](checks/polynomial.py) with [the coefficients and bounds](expected/polynomial.json) used by the example. It exits on the first mismatch. To inspect an individual result, run its script directly, for example `python3 -I -B checks/replay.py`.

The second command checks the mixed allocation with 32,768 participants per cohort and a minimum treatment share of one quarter. It verifies the four-pair budget comparison and prints the conditional probabilities of recommending A for the two example observations. They are `1/2` and `241963/283778`. The implementation takes the allocation draw as an input. A deployment of this rule would also draw the final recommendation with the returned probability.

## Calculation guide

| Programs in `checks/` | What they check |
| --- | --- |
| `replay`, `counts`, `policies`, `identities` | Full count distributions, prior averages, smoothing, stopping and feedback controls |
| `finite`, `sharp`, `twopairs` | One-pair and two-pair bounds and thresholds |
| `polynomial`, `allbudgets` | The degree-twelve cost certificate and the simpler rule for larger cohorts |
| `scales`, `boundary` | Rounding, cancellation and reversal intervals |
| `adaptation`, `tradeoff`, `twogaps`, `drift` | Unknown gaps, weighted overlap, baseline uncertainty and finite comparisons |
| `sizes`, `rare` | Variable cohort sizes and a common rare-outcome scale |

The polynomial certificate checks fixed integer coefficients using rational arithmetic. No numerical fitting is required. The examples test particular cases and steps of the proofs. They neither estimate performance on real participants nor establish the general theorems by simulation.

The code and included reference outputs are distributed under the [MIT License](LICENSE).

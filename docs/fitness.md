# Fitness functions

Training offers two fitness functions. Select one with `--fitness legacy`
(the default) or `--fitness score-priority` in either training command.
`settings.json` records the selected variant. Direct Python callers can pass
the same name to `IndividualPlayer.calculate_fitness()` or the
`GeneticAlgorithm` constructor's `fitness_variant` argument.

## Legacy (`legacy`)

The existing default adds a weighted score gap, a squashed movement bonus,
AI hits relative to CPU hits, and hit and winning streak rewards. It then
multiplies the sum by the squared score-ratio factor and, for a shutout with
more than one AI point, by `1 + AI points / 100`.

The movement bonus grows toward 1,000 and can be multiplied by up to 4 for
balanced left/right movement. It can dominate the score gap; multiplying a
negative subtotal can also distort losing-player rankings. This variant
preserves the previous calculation and does not use CPU movement calibration.

## Score-priority (`score-priority`)

The experimental variant ranks the AI's score gap first. Among
equal gaps, fewer CPU points always wins: a 3–0 result ranks above 5–2.
Returns, hit streaks and movement are bounded tie-breakers; they cannot
overcome either match-result priority. A larger gap always wins even when the
other player has a higher win rate.

Let `P` and `C` be the AI and CPU points, `H` the AI hits, `S` its longest
hit streak, `M` its actual movement count, and `E` the CPU movement baseline
rate times this zone's physical steps. Fitness version 2 is:

```text
gap = P - C
cpu_preference = 0.5 / (C + 1)
budget = 0.25 / ((C + 1) * (C + 2))
returns = H / (H + C + 1)
streak = S / (S + 1)
movement = min(1, M / E) if E > 0 else 0
fitness = gap + cpu_preference
        + budget * (0.7 * returns + 0.2 * streak + 0.1 * movement)
```

The tie-break components total at most `budget`, which is less than the
difference between consecutive CPU-preference values. The fractional total
is also less than one, preserving score-gap order. Movement does not reward
equal numbers of left and right moves. No bonus or multiplier is added for
winning streaks or score ratios; raw counts remain in the individual logs.
Selection uses the numeric fitness distances as well as rank, so this ordering
does not guarantee a particular evolutionary outcome.
Counters must be nonnegative integers no larger than `2**31 - 1`. If a
combination of scores is too large to preserve the ordering in floating-point
arithmetic, calculation raises `ValueError` rather than silently tying ranks.

### Movement calibration

During the first five completed training generations, the reference is the
total number of actual CPU paddle position changes across all play zones
divided by their total physical steps. It includes the current generation,
is shared by its players, and freezes after generation five. Shorter runs
use the partial reference; validation games never contribute. CPU movement
is counted after clamping, including fractional changes; AI movement counts
actual left/right position changes. Fast-forward can give different zones
different numbers of physical steps, so each AI's expected moves are scaled
by its own opportunities.

If no CPU movement was observed, the movement reward is zero and training
logs a warning. A CPU reference is a population-wide activity estimate, not
proof that movement is useful or optimal. `fitness_calibration.jsonl` records
the reference and sample coverage for every completed generation even when
verbose logs are disabled. Direct `calculate_fitness()` calls without a
training calibration receive no movement reward in this variant.

Fitness values and selection probabilities are not comparable between
variants. Checkpoint tensor shapes are unchanged.

!!! warning "Candidate fitness"
    The version 2 ranking is a candidate, not an established performance
    improvement. Small exploratory runs produced stationary elites and worse
    held-out score gaps than the old fitness. See the [benchmark
    findings](benchmark-report.md#exploratory-fitness-comparison) before
    interpreting a new run as evidence of improvement.

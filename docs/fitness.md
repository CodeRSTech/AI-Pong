# Fitness functions

At the end of a generation, AI-Pong needs a way to compare its players. It
calculates a **fitness score** for each one, ranks the population, and uses
those scores during selection. Fitness is a training signal—not a win rate
or a guarantee that a player will perform well in new games.

After gameplay scoring, the top 10% are tested on shared validation
scenarios. A bounded bonus based equally on wins and CPU shutouts contributes
to their selection fitness. See [pooled validation](training/evaluation.md#validation-target)
for the formula and its limitations; the formulas below describe the
underlying gameplay fitness before that bonus.

Two functions are available:

| Function | When to use it |
|---|---|
| `score-priority` | The default experimental function. It combines match results with a movement reward. |
| `legacy` | The earlier weighted formula, useful when investigating older runs. |

Choose either with `--fitness` on `python -m src.train` or
`python -m src.main`. For example, from the repository root with
dependencies installed:

```powershell
python -m src.train --population 20 --generations 1 --fitness legacy
```

The terminal prints the new run directory. Its `settings.json` records the
selected function and version; see [training artifacts](training/artifacts.md)
for the results. Different functions produce different scales of fitness, so
do not compare their numbers directly.

??? info "Using fitness from Python or reading older runs"
    Direct Python callers can pass the same name to
    `IndividualPlayer.calculate_fitness()` or the `GeneticAlgorithm`
    constructor's `fitness_variant` argument; both default to
    `score-priority`.

    Older run settings without a `fitness.variant` field predate selectable
    fitness functions and used the legacy formula. Their `individuals.csv`
    contains fields such as `pre_multiplier_sum` and `score_ratio_multiplier`.

## Score-priority (`score-priority`)

The default's **version 3** combines match results with an experimental
movement incentive. Despite the name, movement can outweigh a better score
gap. The goal is to encourage exploration early, then give results more
influence as the population becomes more active.

Think of the score as a sum of three kinds of evidence:

1. **Match result:** the AI's points minus the CPU's points, plus a preference
   for fewer CPU points.
2. **Returns:** smaller contributions for paddle hits and the longest hit
   streak.
3. **Movement:** a reward based on how often the AI actually changes position
   relative to its physical steps.

### A worked example

Imagine two players in generation 0. Both have 100 physical steps, no paddle
hits and no hit streak; the shared movement weight is 20. These are
illustrative numbers, not results from a trained model.

| | Player A | Player B |
|---|---:|---:|
| AI–CPU score | 3–2 | 1–3 |
| Score gap | +1 | −2 |
| Actual moves | 0 | 50 |
| Movement reward | 0 | 15 |
| Fitness, approximately | 1.167 | 13.125 |

Player A has the better match result, but Player B ranks higher on fitness:
moving on half its steps contributes 15, more than the gap between their
scores. The totals also include the preference for fewer CPU points. This
example is why **score-priority does not mean score always wins**.

!!! warning "Activity is not skill"
    Oscillation or moving away from the ball can earn a large reward while
    losing. An unusually active population can permanently reduce the
    movement weight even if its activity later regresses. Judge experiments
    by held-out wins, losses, score gaps, and shutouts as well as movement.
    Moving every step is an upper reference, not a proven optimal strategy.

??? info "Score-priority version 3 formula"
    Let \(P\) and \(C\) be AI and CPU points, \(H\) AI hits, \(S\) the longest
    AI hit streak, \(A\) actual AI position-changing moves, and \(N\) the play
    zone's physical steps:

    \[
    \begin{aligned}
    G &= P-C, &
    Q_C &= \frac{0.5}{C+1}, &
    B_C &= \frac{0.25}{(C+1)(C+2)},\\
    R &= \frac{H}{H+C+1}, &
    T &= \frac{S}{S+1}, &
    x &= \begin{cases}
    A/N, & N>0,\\
    0, & N=0,
    \end{cases}\\
    D(x) &= \frac{1.5x}{0.5+x}, &
    F &= G + Q_C + B_C(0.7R + 0.2T) + wD(x).
    \end{aligned}
    \]

The movement reward has diminishing returns: movement on 25%, 50%, 75%, and
100% of steps earns 50%, 75%, 90%, and 100% of the current movement weight,
respectively. Invalid positive-step counts above the available steps are
rejected. A direct Python fitness calculation without a physical-step count
receives no movement bonus; the training loop supplies each player's own count.

The score terms still favor larger gaps and fewer CPU points when movement is
equal. Movement does not reward balanced directions, and its maximum
difference of \(w\) can outweigh score differences. Selection uses numeric
fitness distances as well as rank, so this formula does not guarantee a
particular evolutionary outcome.

### Population-based taper

The movement weight starts at 20. After each generation, AI-Pong looks at the
median movement fraction across **all** players and remembers the highest
median seen so far. That high-water mark sets the next generation's shared
weight: more population activity can reduce it, but a less-active generation
cannot increase it again. The minimum weight is 2. Validation scenarios do
not change this progress.

For example, if generation 0's median movement fraction is 0.5, generation
1 uses a weight of 11. These weights and the taper are provisional design
choices, **not empirically established optima**.

??? info "Population-based taper formula"
    For completed generation \(g\), calculate the median movement fraction
    \(m_g\) across **all** its players. The progress high-water mark and
    population-shared weight are:

    \[
    \begin{aligned}
    p_{-1} &= 0, & p_g &= \max(p_{g-1},m_g),\\
    w_g &= 20 - 18p_{g-1}, & w_{g+1} &= 20 - 18p_g.
    \end{aligned}
    \]

### Why compare with physical steps?

The CPU follows the ball only while it approaches the CPU paddle. Comparing
AI movement to CPU movement can therefore understate the AI's available
opportunities. However, assuming the ball spends exactly half its time
travelling each way, or prescribing a fixed 2× or 2.2× CPU count, is not
reliable: trajectories, wall clamps, fast-forward and decision timing vary.
In an interrupted legacy run, 2.2× the CPU count exceeded the AI's physical
steps in 7 of the last 10 fully validated training winners and 17 of their 20
validation scenarios.

Both counts measure position changes, not distance: even a tiny CPU move
counts, while an AI action against a wall does not. Per-zone physical steps
account for different fast-forward opportunities but do not measure whether a
move was useful. See [movement telemetry](training/artifacts.md#comparing-ai-and-cpu-movement)
for the legacy-run analysis command.

??? note "Version 2 and recorded calibration"
    Older score-priority version 2 used five-generation CPU movement
    calibration and movement only as a small tie-breaker. Version 3 no
    longer uses the CPU count in fitness; its `fitness_calibration.jsonl`
    records the generation median, high-water mark and weights, even when
    verbose logging is disabled. Read old calibration records using the
    `fitness.version` in their `settings.json`; their fields differ.
    Population snapshots are not an exact training-resume mechanism and do
    not persist this population-level progress.

## Legacy (`legacy`)

The legacy function combines score gap, movement, hits, and streaks, then
applies score-ratio and possible victory multipliers. It is available for
comparison with earlier runs, not as a promise of equivalent results across
changed simulation versions.

??? info "Legacy fitness formula"
    Let \(P\) and \(C\) be the AI and CPU points, \(L\) and \(R_m\) the
    left and right move counts, \(H_A\) and \(H_C\) the AI and CPU paddle
    hits, \(S_H\) the longest AI hit streak, and \(S_W\) the longest AI
    winning streak. Define \(\operatorname{squash}(x,k)=k\tanh(x/k)\):

    \[
    \begin{aligned}
    q &= \begin{cases}
    \dfrac{\min(L,R_m)}{\max(L,R_m)}, & L>0 \text{ and } R_m>0,\\
    0, & \text{otherwise},
    \end{cases}
    &
    r &= \frac{P}{C+1},\\
    G &= 17(P-C), &
    M &= \operatorname{squash}(L+R_m,1000)\,2^{2q},\\
    H &= 2H_A\frac{H_A}{H_C+1}, &
    T &= 2.5S_H,\\
    W &= \operatorname{squash}(S_W,5), &
    V &= \begin{cases}
    1+\dfrac{P}{100}, & P>1 \text{ and } C=0,\\
    1, & \text{otherwise},
    \end{cases}\\
    F_{\text{legacy}} &= (G+M+H+T+W)(r+1)^2V.
    \end{aligned}
    \]

The movement bonus approaches 1,000 and can be multiplied by up to 4 for
balanced left/right movement. It can dominate the score gap; multiplying a
negative subtotal can also distort losing-player rankings. This function
does not use CPU movement calibration.

## Comparing variants

Fitness values and selection probabilities are not comparable between
variants or score-priority versions. Checkpoint tensor shapes are unchanged.
The original version-2 implementation remains available at Git revision
`af369b2` for isolated comparisons; it is not a selectable policy in
version 3.

!!! warning "Default does not imply improved performance"
    Version 3's performance improvement has **not been established**.
    Limited exploratory runs of version 2 showed stationary elites and worse
    held-out score gaps. See the
    [benchmark findings](benchmark-report.md#exploratory-fitness-comparison)
    and evaluate with independent seeds and held-out scenarios.

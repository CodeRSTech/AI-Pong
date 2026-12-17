# Fitness functions

Training uses **score-priority** by default. Choose a function in either
training command with `--fitness score-priority` or `--fitness legacy`.
`settings.json` records the selected variant. Direct Python callers can pass
the same name to `IndividualPlayer.calculate_fitness()` or the
`GeneticAlgorithm` constructor's `fitness_variant` argument; both default to
`score-priority`.

Older run settings without a `fitness.variant` field predate selectable
fitness functions and used the legacy formula. Their `individuals.csv`
contains fields such as `pre_multiplier_sum` and `score_ratio_multiplier`.

## Score-priority (`score-priority`)

This is the current default. It ranks the AI's score gap first. Among equal
gaps, fewer CPU points always wins: a 3–0 result ranks above 5–2. Returns,
hit streaks and CPU-calibrated movement are bounded tie-breakers; they cannot
overcome either match-result priority. A larger gap wins even when the other
player has a higher win rate.

Let \(P\) and \(C\) be the AI and CPU points, \(H\) the AI hits, \(S\) its
longest hit streak, \(M\) its actual movement count, and \(E\) the CPU
movement baseline rate times this zone's physical steps:

\[
\begin{aligned}
G &= P-C, &
Q_C &= \frac{0.5}{C+1}, &
B_C &= \frac{0.25}{(C+1)(C+2)},\\
R &= \frac{H}{H+C+1}, &
T &= \frac{S}{S+1}, &
D &= \begin{cases}
\min(1, M/E), & E>0,\\
0, & E=0,
\end{cases}\\
F_{\text{score-priority}} &= G + Q_C +
B_C(0.7R + 0.2T + 0.1D).
\end{aligned}
\]

The tie-break components total at most \(B_C\), less than the difference
\(2B_C\) between consecutive CPU-preference values. This preserves the
fewer-CPU-points ordering; the fractional terms also preserve score-gap
priority. Movement does not reward balanced left/right counts. Selection uses
numeric fitness distances as well as rank, so this ordering does not guarantee
a particular evolutionary outcome.

### Movement calibration

During the first five completed training generations, the reference is the
total number of actual CPU paddle position changes across all play zones
divided by their total physical steps:

\[
\rho_{\text{CPU}} =
\frac{\sum_{\text{calibration zones}} \text{CPU position changes}}
     {\sum_{\text{calibration zones}} \text{physical steps}},
\qquad E = \rho_{\text{CPU}} \times
\text{this zone's physical steps}.
\]

The current generation is included; the measured rate is shared by its
players and freezes after generation five. Shorter runs use the partial
reference, and validation games do not contribute. CPU movement counts
fractional position changes after clamping. AI movement counts actual
left/right position changes. Fast-forward can give different zones different
numbers of physical steps, so each AI's expected moves are scaled by its own
opportunities.

If no CPU movement was observed, the movement reward is zero and training
logs a warning. A CPU reference is a population-wide activity estimate, not
proof that movement is useful or optimal. `fitness_calibration.jsonl` records
the reference and sample coverage for every generation even when verbose
logs are disabled.

## Legacy (`legacy`)

Select this to reproduce the previous weighted fitness. Let \(P\) and \(C\)
be the AI and CPU points, \(L\) and \(R_m\) the left and right move counts,
\(H_A\) and \(H_C\) the AI and CPU paddle hits, \(S_H\) the longest AI hit
streak, and \(S_W\) the longest AI winning streak. Define
\(\operatorname{squash}(x,k)=k\tanh(x/k)\):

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
variants. Checkpoint tensor shapes are unchanged. !!! warning "Default does not imply improved performance"
    Score-priority is the default, but its performance improvement has
    **not been established**: limited exploratory runs showed stationary
    elites and worse held-out score gaps. See the
    [benchmark findings](benchmark-report.md#exploratory-fitness-comparison)
    and evaluate with independent seeds and held-out scenarios.

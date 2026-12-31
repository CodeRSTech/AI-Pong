# Benchmark findings and algorithm limitations

## Exploratory fitness comparison

The version 2 candidate fitness prioritizes score gap and fewer CPU points
over bounded return and movement signals. A small paired headless experiment
compared it with the previous formula using the current simulation and the
same timing for both. Each policy trained 100 players for 30 generations
with seeds `334` and `335`, a 12-second timeout, 30 FPS, speed 2.5, and
3 steps per frame. Each final generation's fitness winner was assessed on
the same 20 held-out scenarios, seed `10001`, with durations of 6–12 seconds.
The evaluation seed differed from training; evolution and later serves can
diverge between policies even when their initial training seeds match.

| Training seed | Policy | Wins / 20 | CPU shutouts / 20 | Mean score gap | Games with no AI points |
|---|---|---:|---:|---:|---:|
| 334 | Previous | 0 | 0 | -8.55 | 15 |
| 334 | Candidate | 0 | 0 | -8.90 | 18 |
| 335 | Previous | 0 | 0 | -5.65 | 14 |
| 335 | Candidate | 0 | 0 | -8.65 | 18 |

In the first five held-out games, the two candidate elites averaged 4.4 and
0 actual paddle moves respectively; the previous elites averaged 1,481.2
and 1,776.4. The first candidate selected Stay in 99.5% of decisions;
the second never selected an effective single-direction action. This
observation does not establish why they stopped moving.

Two preliminary alternatives did not establish a remedy. With 30 players,
10 generations, 4-second training games and seeds 334–336, aggregating two
training games per generation still produced elites that made zero moves on
the 20-scenario held-out suite. Replacing 30% of each next generation with
fresh random players led to mean movement of 4.1, 77.55 and 682.7 moves
respectively, but no wins in any of the three held-out suites. These were
exploratory changes to the experiment, not changes to the application's
selection or reproduction.

These are small, short experiments, not proof of general performance. The
30 FPS and 3 steps per frame are much lower than the defaults of 144 and 15,
so even the 12-second experiment has far fewer decision opportunities per
generation than a default-timing run. The candidate may encourage camping;
its improvement is **not established**. Compare future runs using recorded
settings, independent seeds and held-out scenarios, and report score gaps,
shutouts and movement as well as win rates.

## Local rendered run and collision investigation

The local rendered run started at 14:14 on December 11, 2026 and completed
30 generations with 200 individuals, training seed `456457`, 25-second
generations and two fresh validation games per generation. The generation 0
fitness winner scored 11–35 during training and lost both validation games;
the generation 29 winner scored 5–0 during training and won both validation
games, but did not shut out the CPU in either. Across the changing elites and
their changing validation scenarios there were 42 wins, 18 losses and 2
shutouts. These are not 60 trials of one player or a fixed test suite. See the
local [settings](benchmark-data/local-rendered-20261211/settings.json),
[metrics](benchmark-data/local-rendered-20261211/metrics.csv),
[validation](benchmark-data/local-rendered-20261211/validation.csv) and
[scenarios](benchmark-data/local-rendered-20261211/validation_scenarios.jsonl).
The generation-29 checkpoint SHA-256 is
`e26eedfa89a5680c7b883d1e445837371d1bcfe5a3425e3de4cfca599d9d10e7`.

The user observed a tendency to remain at the right edge and some near misses.
In short pre-fix replays of the local generation 0, 10 and 29 elites on seeds
72601–72603, respectively 435, 398 and 8 of 3,000 decisions were within 20
pixels of the rightmost legal paddle center. This limited sample does not
establish why a particular player stays near an edge. On generation 29, seed
72602, the old simulation counted hits at four consecutive decisions
(786–789) before a CPU point at decision 790. Separate collision tests
confirmed that overlapping, unseparated contacts could count repeatedly.

The old impact steering also used floor division: for an 80-pixel paddle,
offsets of -20 and +20 pixels produced -30° and 0° changes respectively.
That asymmetry was not the intended continuous, symmetric response. The
current simulation now separates a paddle contact and uses continuous signed
steering, with up to 30° at either edge. The [browser demo](web-demo.md#reading-a-rally)
shares this steering but caps the final angle more tightly and omits fast-forward. See
[simulation rules](architecture/simulation-rendering.md). These changes
address confirmed physics defects, not proof that all near misses or the
observed right-side tendency are fixed. Old trace results and old training
scores were produced under the former rules and cannot be reproduced exactly
using the new physics. Those historical runs did not establish a performance
gain.

These historical runs also predate shallow-trajectory fast-forward. Current
training and evaluation may execute more physical decisions and scoring
opportunities within the same timeout budget, so their scores are not directly
comparable to these results. Evaluating an old checkpoint now uses the new
policy; the benchmark provenance and warning distinguish it from training.

## Recent post-fix headless run

The [headless benchmark run](https://github.com/CodeRSTech/AI-Pong/actions/runs/48854389193)
was completed after the confirmed collision-contact separation and continuous
signed-steering fixes, with shallow-trajectory fast-forward enabled. It trained
100 networks for 40 generations with training seed `45545`, then evaluated
each generation's fitness winner in one fixed benchmark game using seed
`15456`. The run completed and validated all 40 generations.
The downloaded source artifact is `headless-benchmark-48854389193-1`.

This run is a **post-fix baseline**, not a measurement of the newer
`7 → 10 → 8 → 2` architecture: its checkpoint artifacts were produced before
that topology change. It is useful for documenting the corrected simulation
and benchmark workflow, but it must not be presented as evidence that the
larger network is better.

| Run | Population | Generations | Benchmark games | Wins / losses / ties | Final generation score | Final mean difference |
|---|---:|---:|---:|---:|---:|---:|
| Headless run `48854389193` | 100 | 40 | 40 total, one per generation | 23 / 16 / 1 | 13–8 | +5 |

The generation-0 winner lost its benchmark game 28–207. The generation-39
winner won 13–8; this is the last generation's result, not proof that it is
the best generalizing model. Because each row evaluates a different
generation winner and the suite uses one game per generation, these results
do not establish reliability or isolate the effect of the architecture.

The [benchmark CSV](benchmark-data/run-48854389193/benchmark.csv),
[individual outcomes](benchmark-data/run-48854389193/scenarios.jsonl),
[run provenance](benchmark-data/run-48854389193/provenance.json),
[training metrics](benchmark-data/run-48854389193/training-metrics.csv),
[training validation](benchmark-data/run-48854389193/training-validation.csv),
and [commands](benchmark-data/run-48854389193/commands.txt) preserve the
evidence. The generated [win-rate](benchmark-data/run-48854389193/win-rate.svg)
and [score-difference](benchmark-data/run-48854389193/score-difference.svg)
plots show the per-generation outcomes.

Selection retains three copies of each elite and chooses other survivors
probabilistically before restricting the mating pool. That can reduce variety,
but the saved artifacts do not record sufficient population-wide genetic
diversity to establish that it caused the observed behavior. Measuring
diversity is a future investigation, not a reason to change GA or fitness
constants without evidence.

## What this run shows

The [cloud run](https://github.com/CodeRSTech/AI-Pong/actions/runs/48629337279)
trained 200 networks for 30 generations with seed `456457`. Each generation's
fitness winner was then evaluated against the **same two** scenarios using
benchmark seed `2678`. The completion record reports 60 evaluations: two
scenarios repeated for each of 30 different elites, not 60 independent games
of one model. All 30 recorded checkpoint hashes were checked against the
downloaded checkpoints, and the per-scenario scores were checked against the
summary.

| Fitness winner | Benchmark wins / losses / ties | AI points | CPU points | Mean AI minus CPU points |
|---|---:|---:|---:|---:|
| Generation 0 | 0 / 2 / 0 | 135 | 633 | -249 |
| Generation 28 | 1 / 1 / 0 | 57 | 36 | +10.5 |
| Generation 29 | 1 / 1 / 0 | 88 | 86 | +1 |

Generation 28 is included because it has the highest mean score difference
on this two-scenario suite; generation 29 is the last generation, not
necessarily the best. The winning rate reached 1 out of 2 for several elites,
but never 2 out of 2. Results fluctuate, including a loss in both scenarios
at generation 22. These observations suggest later elites can perform better
on these particular scenarios, but do not establish reliable improvement or
generalization. The score counts reflect accelerated simulation steps, not
scores expected in a real-time human match.

![Win rate across the two fixed benchmark scenarios](benchmark-data/run-48629337279/win-rate.svg)

![Mean score difference across the two fixed benchmark scenarios](benchmark-data/run-48629337279/score-difference.svg)

The [benchmark CSV](benchmark-data/run-48629337279/benchmark.csv),
[individual outcomes](benchmark-data/run-48629337279/scenarios.jsonl), and
[run configuration](benchmark-data/run-48629337279/provenance.json) preserve
the evidence, alongside the original
[training metrics](benchmark-data/run-48629337279/training-metrics.csv) and
[training validation](benchmark-data/run-48629337279/training-validation.csv).
The original workflow artifact also includes checkpoints, commands and logs
while the artifact is retained.

## A closer look at missed returns

To investigate rather than guess, the generation 0, 28 and 29 checkpoints
were each replayed for **1,000 simulation decisions** under seeds `72601`,
`72602`, and `72603`, distinct from the original benchmark seed. These are
short traces from new seeded initial states, not full benchmark games. The
same seed starts each checkpoint from the same random setup, but trajectories
and later respawns can diverge as actions differ.

| Checkpoint | Total AI / CPU points | AI paddle hits | Both direction outputs active | Neither output active |
|---|---:|---:|---:|---:|
| Generation 0 | 2 / 4 | 6 | 2,014 / 3,000 decisions | 4 / 3,000 |
| Generation 28 | 4 / 1 | 9 | 40 / 3,000 | 1,241 / 3,000 |
| Generation 29 | 2 / 0 | 9 | 0 / 3,000 | 889 / 3,000 |

When both outputs are active, `IndividualPlayer.apply_move` cancels movement;
when neither is active, it also stays still. This is not automatically wrong:
the correct action may be to wait. However, the initial elite activated both
directions on about 67% of sampled decisions. In one observed miss (generation
0, seed `72602`), both outputs were active at the last recorded paddle-height
overlap and the ball was about 132 pixels outside the paddle's horizontal
collision range. In one generation 28 miss on that seed, the gap was about
6 pixels while the action was right. These observations describe individual
misses, not proof that changing the action encoding would prevent them: the
earlier trajectory, wall bounce and available time to move also matter.
The reported crossing uses the last vertically overlapping step with no
simultaneous wall or scoring event, after the paddle's action and before
collision checks; no crossing is inferred if such a step was not recorded.

The [diagnostic data](benchmark-data/run-48629337279/diagnostics.json) records
all action counts, checkpoint hashes, scores and observed miss geometry.
It was generated on CPU with Python 3.14.3, NumPy 2.5.4 and PyTorch
2.14.1+cpu using the code in this revision; the underlying simulation code
was based on benchmark commit `be3eb8ed331688bf97963078ed8aa845cd1f25c9`.
To reproduce the historical trace table, check out commit `b511beb`, which
contains the diagnostic helper and the pre-correction physics. The command
below illustrates the trace method; on current code it uses the corrected
physics and will produce different results. Keep the output path unused:

```powershell
python -m scripts.diagnose_checkpoints --checkpoint "headless-benchmark-48629337279-1\training\20261210T193318.503353\checkpoints\p0gen0.pt" --checkpoint "headless-benchmark-48629337279-1\training\20261210T193318.503353\checkpoints\p0gen28.pt" --checkpoint "headless-benchmark-48629337279-1\training\20261210T193318.503353\checkpoints\p0gen29.pt" --seed 72601 --seed 72602 --seed 72603 --steps 1000 --output diagnostic-results.json
```

Different hardware and library versions can change exact results. The traces
alone do not establish win rates, and the generation 28 checkpoint was chosen
using the original fixed suite, so that suite is not a held-out test.

## Likely limitations and how to investigate them

| Observation or hypothesis | Potential countermeasure | Evidence needed before adopting it |
|---|---|---|
| Two simultaneous direction signals cancel. The generation 0 trace frequently selected both. | Experiment with three mutually exclusive actions: left, stay or right. This changes network and browser compatibility and would require retraining. | Compare action distributions, missed returns and held-out win rates across multiple paired training seeds. Do not assume every no-op is harmful. |
| Fitness includes movement and hit bonuses as well as score difference. Selection can favor a high composite score rather than a good win rate. | Test a simpler objective or reduced movement incentives; retain diagnostic fitness breakdowns. | Recalculate contributions and compare candidate objectives with the same scenarios and seeds. A correlation is not proof of cause. |
| Each individual is selected from its own training experience, while only two fresh games and two fixed benchmark scenarios assess elites here. | Train or rank candidates over more varied starting states and reserve separate evaluation seeds. | Repeat full experiments with independent training seeds and held-out scenarios; measure variability and compute cost. |
| Elitism and reproduction can reduce population diversity; the best training-fitness player can vary between generations. | Measure diversity and experiment with selection pressure or additional varied candidates. | Track population diversity and held-out performance over multiple runs before changing GA constants. |
| Ball and paddle physics are discrete; scoring occurs before paddle collision checks, and the AI and CPU use different movement policies. The asymmetric steering and repeated-contact defects described above are now corrected. | Compare an explicit rule-based interception baseline under identical physics. Consider swept collision only if another reproducible defect is demonstrated. | Replay edge cases with pre-action state and collision geometry; report ties and score margins. A baseline is not present in the published traces. |

None of these proposed changes is a verified fix. Evaluate one change at a
time, preserve the current model and comparable settings, and use more
independent seeds before attributing an improvement to it.

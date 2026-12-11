# Benchmark findings and algorithm limitations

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
For each saved checkpoint, the following command can reproduce the trace
method; pass the three checkpoint paths and seeds together to reproduce the
table. Keep the output path unused:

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
| Ball and paddle physics are discrete; scoring occurs before paddle collision checks, and the AI and CPU use different movement policies. Some misses may be caused or amplified by simulation rules rather than the network. | Add targeted collision-edge tests and compare an explicit rule-based interception baseline under identical physics. Consider swept collision only if a reproducible defect is demonstrated. | Replay edge cases with pre-action state and collision geometry; report ties and score margins. A baseline is not present in the published traces. |

None of these proposed changes is a verified fix. Evaluate one change at a
time, preserve the current model and comparable settings, and use more
independent seeds before attributing an improvement to it.

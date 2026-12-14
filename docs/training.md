# Training tips

## Generation timeout

`TIME_OUT` in `src/variables.py` defaults to 12 seconds per generation. Increase it if players need more time to rally and score. `-1` means no timeout for an interactive `Game`; training commands require a finite positive timeout.

## Population size

The initial population size defaults to 200. Choose another size with `python -m src.train --population 100`. A larger population explores more candidate networks per generation but requires more computation and memory. The GA restores this target size between generations.

## Mutation and selection

Mutation settings are currently code constants rather than CLI options: offspring use a mutation scale of `0.2`, and each parameter has the network's default mutation probability of `0.1`. The GA's elite factor (`0.1`) and crossover rate (`0.4`) are in `src/ga/ga_core.py`. Each run records its seed and settings in `settings.json`, one training row per generation in `metrics.csv`, and validation summaries/scenarios in `validation.csv` and `validation_scenarios.jsonl`.

## Update rate, speed, and simulation steps

`FPS` is the base update rate; `SPEED` multiplies the Arcade update rate and is also passed to play zones to affect paddle movement. `STEPS_PER_FRAME` (default 15) determines the number of normal-time ticks evaluated on each Arcade update. The approximate tick rate is `FPS × SPEED × STEPS_PER_FRAME` per normal-time second. The per-tick time increment is scaled so `TIME_OUT` remains a normal-time budget, not a number of physical steps.

Shallow trajectories receive independent extra physical steps, up to 5× near horizontal; see [simulation rules](architecture/simulation-rendering.md). Each zone has the same timeout budget but may get a different number of decisions and scoring opportunities. This changes fitness and prevents direct comparison with runs before fast-forward. `settings.json` records the policy; benchmark provenance records both the training and evaluation policies and warns when they differ. Fast-forward alone does not change checkpoint shapes, but 2.0.0's three-output network does: older two-output Python checkpoints require retraining. See [migration guidance](releases/2.0.0.md#compatibility-and-migration).

Headless runs report progress every tenth of each generation, including measured normal-time ticks per second. Fast-forward may increase computation and wall-clock runtime even though it reduces the normal-time budget spent waiting for shallow rallies. `--torch-threads` controls PyTorch's CPU intra-op parallelism and defaults to one thread for these small batched networks.

Rendered `src.main` training and `src.tester` playback use synthesized paddle-hit, wall-bounce, and scoring sounds by default. Use `--no-sound` to mute either rendered command. Headless training does not initialize or play sounds.

Press **N** in either rendered window to hide or show the network panel. The
panel starts visible. Hiding it narrows the window to the unchanged court and
skips the panel's drawing and display-only inference; the setting persists
across training and validation phases in the same window.

## Rendered generation lifecycle

`python -m src.main` keeps one Arcade window open while it moves through
generation gameplay, fitness and checkpointing, the elite's configured visible
validation scenarios, selection, and reproduction. The window shows the
current generation and phase; during validation it also shows scenario
progress, the live score, and the accumulated win/loss/tie record. Closing the
window interrupts the run without launching another generation. A finite
`--generations` limit leaves the window open with a completion status.

Validation advances in fixed-delta batches so the rendered suite uses the same
scenario setup, timing, and metrics as headless validation without blocking
Arcade's event loop for the entire suite. All configured scenarios are played
visibly in rendered runs, so the between-generation portion takes longer than
headless validation.

### Saving and assessing a rendered run

Start a fresh **rendered** run with `python -m src.main`, for example:

```powershell
python -m src.main --population 200 --generations 30 --seed 456457 --timeout 25 --output-dir runs
```

The window displays gameplay and validation. When the configured generation
limit is reached, it remains open with a completion status; close it before
analyzing files. You can also close it earlier. The terminal prints the
timestamped run directory. `--generations` may be omitted for an unbounded
run, but closing during gameplay or validation leaves the current generation
incomplete. Checkpoints and metrics are saved before validation; a checkpoint
alone does not mean that generation's validation finished.

After the window **and training process have stopped**, evaluate only the
fully validated prefix with a different seed and a new output directory:

```powershell
python -m scripts.benchmark_training --run-dir "runs\<timestamp>" --output-dir "runs\rendered-report" --rendered-prefix --seed 10001 --games 20
```

`--rendered-prefix` is an explicit confirmation that the source run is no
longer active; it does not stop or lock the training process. The helper
checks for changes during evaluation, but cannot prove a process is stopped.
It checks metrics, validation summaries, scenario counts and checkpoints;
malformed or inconsistent data fail instead of being silently skipped.
It reports the configured and fully validated generation counts and excludes
at most one generation whose metrics were written before validation finished.
A run with no fully validated generation cannot yet be assessed. A report's
`complete.json` means **the evaluation finished**, not that training reached
its configured limit; `provenance.json` records that source completion is
unverified. `summary.txt`, the CSV and the graphs make the results easier to
review and document. Raw inputs remain in the original run folder.

Evaluation itself is headless and uses fixed normal-time ticks. The *training*
run remains rendered: its gameplay steps use frame deltas and may differ with
display timing or system load. Even identical settings and seeds do not make a
rendered training run equivalent to a cloud headless run. For a manually
selected generation, use `checkpoints\p0gen<N>.pt` rather than assuming
`elite_model.pt` is the best model. The [homepage demo](web-demo.md) currently
uses a legacy two-output model and cannot export these new checkpoints.
The [benchmark findings](benchmark-report.md) show how to explain results and
limitations without overstating them.

## Checkpoints

Each training run creates a timestamped subdirectory under `runs/` (or the path specified with `--output-dir`). It contains `settings.json`, `metrics.csv`, `validation.csv`, `validation_scenarios.jsonl`, `elite_model.pt`, and top-player checkpoints under `checkpoints/`. Metrics and the generation checkpoints, including `elite_model.pt`, are saved after fitness ranking and before validation. The elite file is overwritten each generation with that generation's fitness winner; it is not the best-ever model and may not pass validation. Validation records are appended after the entire scenario suite finishes. The [1.4.0 release notes](releases/1.4.0.md#run-directory-and-artifact-formats) describe the original artifact fields and timing; use the [2.0.0 artifact additions](releases/2.0.0.md#commands-and-run-artifacts) and the current telemetry fields below for subsequent changes.

Runs also write `individuals.csv` after fitness ranking and `ga_lineage.jsonl` after reproduction. Disable these two artifacts with `--no-verbose-logs`; `settings.json` records `verbose_logging`. An interrupted rendered run can therefore have an individual row set without a corresponding completed lineage record.

`individuals.csv` has one row per individual per completed fitness calculation, with zero-based rank. Its exact columns are:

```text
generation,rank,uid,origin,source_uid,parent_1_uid,parent_2_uid,crossover_cut_start,crossover_cut_end,age,player_score,cpu_score,score_gap,score_ratio,player_hits,cpu_hits,hits_ratio,hit_streak,winning_streak,left_moves,right_moves,total_moves,moves_ratio,normal_ticks,physical_steps,serves_total,serves_unsaveable_ai,serves_unsaveable_cpu,gap_score,move_bonus,hits_score,hits_streak_score,winning_streak_score,pre_multiplier_sum,score_ratio_multiplier,victory_bonus_multiplier,fitness,move_bonus_share,had_negative_pre_multiplier
```

The decomposition is captured from the fitness calculation, not the display text. A move-bonus share divides by `max(abs(pre_multiplier_sum), 1e-9)`. The victory multiplier is the one actually applied; the existing display text uses a different value. `normal_ticks` and `physical_steps` distinguish timeout ticks from a zone's fast-forwarded decisions. The initial ball counts as one serve; each unsaveable counter covers only serves directed at that paddle.

Each `ga_lineage.jsonl` object contains these exact top-level fields:

```text
generation,render,wall_time_seconds,simulated_time_seconds,configured_timeout_seconds,normal_ticks,mean_physical_steps_per_zone,population_size,best_fitness,mean_fitness,median_fitness,min_fitness,negative_pre_multiplier_count,mean_move_bonus_share,mean_moves_ratio,num_elites,elite_uids,elite_copies_added,probabilistic_survivors,culled_count,post_cull_size,post_repopulate_fresh_uids,mating_pool_size,mating_pool_unique_uids,mating_pool_uids,mating_pool_unique_sources,matings,mutation_scale,mutation_probability,dropped_before_next_gen_uids,next_gen_origin_counts,next_gen_unique_lineage_count
```

`wall_time_seconds` measures generation gameplay, excluding validation and reproduction. `elite_copies_added` entries have `uid` and `source_uid`; `probabilistic_survivors` entries have `uid`, `rank`, `fitness`, `favourable_factor`, and `was_already_elite`. `matings` entries have `parent_1_uid`, `parent_2_uid`, `parent_1_source_uid`, `parent_2_source_uid`, `is_clone_self_cross`, `cut_points`, `child_1_uid`, and `child_2_uid`. `cut_points` holds the two actual intervals, one per reciprocal child, in child order. Dropped IDs include both repopulation truncation and replacement by offspring. Origin counts use `elite_clone`, `survivor`, `offspring`, and `fresh_random`; unique lineage counts use the immediate source ID where present, otherwise the individual's ID. UUIDs are tracking identities, not reproducible seed-derived values.

## Serve geometry and reachability

Training and validation share direction-specific, geometry-derived spawn bounds recorded in `settings.json` under `spawn`. Set the target with `--target-unsaveable-rate` (default `0.01`); benchmark evaluation uses the source run's recorded target. Positions are uniform within the resolved rectangle, and horizontal speed is uniformly sampled from 12%–32% of ball speed with either sign. The receiving paddle's collision plane is `paddle_height + ball_height / 2` at the top and `height - paddle_height - ball_height / 2` at the bottom. Arrival steps are the vertical distance to that plane divided by `abs(vy)`; horizontal motion is folded between ball-center wall margins with a triangle-wave reflection. A serve is counted reachable if the landing point is within paddle half-width plus ball half-width plus arrival steps times the paddle speed cap. The AI cap is `max(2, speed)` and the CPU cap is `speed`.

This is an ideal physical-capability estimate, **not** a prediction of the CPU's damped tracking or of the AI's actions. It uses continuous arrival and ideal reflections; the simulation's discrete collision and wall handling can differ. Bounds are cached per geometry and calibrated by deterministic midpoint quadrature over uniform initial paddle centers, ball positions, and serve velocities. The target is 1%; a small tolerance avoids collapsing the rectangle when the target is just below the achievable minimum. If the full safe rectangle is already below the target, it is retained. When even the best sampled rectangle exceeds the target (for example, a very wide court or slow paddle), bounds fall back toward the lowest estimated rate and the recorded estimate can exceed 1%. Rates for actual gameplay depend on paddle positions at respawn and need not match the calibration distribution.

The calibration uses 32 midpoint samples each for horizontal position, speed fraction, and vertical position, with both horizontal signs; the uniform paddle-center coverage is integrated exactly. The safe horizontal interval is just inside the ball's wall margins; the safe vertical interval is just inside the two paddle collision planes. Start with the full interval and use it if its estimated rate is at most the target. Otherwise, evaluate a point at the horizontal center and the far vertical plane. If that estimate exceeds 125% of the target, scan 33 horizontal centers from the left margin to center, preferring the closest to center whose estimate is at most 95% of target, or the lowest estimated point if none qualifies; mirror the chosen center for upward serves. If the best point still exceeds 125% of target, use that point. Otherwise set the effective target to `max(target, 1.15 * point_rate)`, bisect the horizontal half-width for 24 iterations at the far plane, retain 75% of that width, then bisect the vertical interval's fraction for 24 iterations. The interval extends from the far plane toward the receiver. These are bounded numerical estimates rather than a proof that a globally optimal rectangle was found.

Run `python -m src.tester` to load the newest run directory containing an elite checkpoint, or specify a file with `python -m src.tester --checkpoint path\to\model.pt`. The viewer also accepts `--runs-dir` to change the default search root (`runs`). Existing checkpoints are not used to resume evolution: each training invocation creates a fresh population and a new run directory.

## Validation target

**Recommended:** use `--validation-games 20` or a higher count when assessing an elite's reliability. The default of 2 is intended for quick developmental feedback; a green indicator from such a small suite is not a robust assessment. Larger suites take longer, especially when rendered, and still do not guarantee performance on every possible scenario.

```console
python -m src.main --validation-games 20
python -m src.train --validation-games 20
```

Every generation's elite is tested in 2 fresh scenarios by default in both training modes. Use `--validation-games 20` (or another positive count) for a larger suite. Ball and paddle positions and ball direction vary, and game duration ranges from 6–18 seconds. Both paddles use the same `PADDLE_WIDTH` setting as training and tester playback (80 pixels by default); edit `src/variables.py` to change it. The target remains at least 95% wins and 90% CPU shutouts. With 2 games, both must be wins and CPU shutouts, and the small sample provides limited evidence of reliability. Reaching the target is recorded and shown in green in the rendered `src.main` window; validation is informational and does not affect fitness ranking or selection.

Earlier versions randomized paddle width from 50–120 pixels. Removing that draw also changes the other scenario values produced for the same seed, so results from the earlier validation policy are not directly comparable. New run settings and scenario records contain the actual width. Benchmarking uses the width recorded in the source run, or the historical 80-pixel training default for older settings without a width.

## Headless learning benchmark

The local evaluator compares each generation's saved fitness winner against
the same separately seeded scenarios. First train a finite headless run, then
evaluate its completed run directory:

```console
python -m src.train --population 20 --generations 5 --seed 334
python -m scripts.benchmark_training --run-dir "runs\<timestamp>" --output-dir benchmark-results --seed 10001 --games 20
```

Replace `<timestamp>` with the directory printed by training. The output
directory must not already exist. The evaluator's seed must differ from the
training seed modulo `2**32`; `--games` defaults to 20 fixed scenarios per
generation, separately from training's `--validation-games` (default 2 fresh
scenarios). The helper requires all configured generations in `metrics.csv`
and `validation.csv` and their compatible elite checkpoints. Missing or
incomplete inputs fail rather than producing a partial curve.

For a stopped rendered run, use
[`--rendered-prefix`](#saving-and-assessing-a-rendered-run) instead. Old
two-output checkpoints need their original code/environment, not this
version's three-output evaluator.

!!! note "Historical hosted workflow"
    The manually dispatched **Headless benchmark** GitHub Actions workflow
    was removed on December 13, 2026 to avoid accidental billing. It cannot
    currently be launched from the Actions tab. The local evaluator remains
    supported; this update does not restore hosted training.

Previously downloaded `headless-benchmark-...` artifacts use the following
layout. For local evaluation, the contents of `results/` are written directly
to the specified output directory; workflow command/training logs are not
created by the evaluator.

| Artifact | Contents |
|---|---|
| `training/<timestamp>/` | Original settings, metrics, validation results, elite and per-generation checkpoints |
| `results/benchmark.csv` | Per-generation wins, losses, ties, rates, aggregate scores, mean score difference and checkpoint SHA-256 |
| `results/scenarios.jsonl` | Initial scenario parameters and outcomes for every checkpoint and game |
| `results/win-rate.svg`, `results/score-difference.svg` | Learning curves against the fixed suite |
| `results/provenance.json`, `results/requirements-freeze.txt` | Seeds, settings, evaluation revision, environment, benchmark command and installed package versions |
| `results/complete.json` | Completion marker and expected generation and game counts |
| `commands.txt`, `training.log`, `benchmark.log` | Actual workflow commands and logs |

Win rate counts only games in which the AI scores more than the CPU; ties are
not wins. Score difference is AI points minus CPU points, averaged over games.
A CPU shutout means zero CPU points, including a scoreless tie, so it is not
necessarily a win. Training fitness is a separate composite score and is not a
win rate. Generation zero is the first generation's fitness winner, not a
random-agent baseline; the saved winner is not necessarily the best-ever
model. Fixed scenarios improve comparability, but repeated evaluation on one
suite and a single training seed do not establish generalization or
training-run variability. The graphs describe performance against this CPU
opponent only; they do not prove that training improved the AI.

Runtime depends strongly on generation count, population, timing settings and
evaluation games. Increase the evaluation count for stronger evidence, but
choose a workload suitable for the machine. Training cannot resume from its
checkpoints.
The benchmark writes `complete.json` only after all evaluations and graphs are
finished; do not treat partial results without it as a completed benchmark.

For historical configuration comparisons, the earlier cloud settings were:
200 individuals, 30 generations, training seed `456457`, 25-second
generations, 2 fresh validation games and 2 benchmark games with seed `2678`,
using FPS 144, speed 2.5 and 15 steps per frame. The old run took about
57 minutes for training and 2 minutes 20 seconds for its fixed-suite
evaluation, excluding setup and upload. Reusing these settings with current
code is a configuration comparison, not a replay of identical trajectories
or a controlled measurement of one algorithm change.

For a manual reproduction on a compatible machine, check out the recorded
commit, reconstruct the Python environment using the recorded package versions
and CPU PyTorch wheel source, and use the commands in `commands.txt`. Training
creates a new timestamped directory, so update the evaluator's `--run-dir` to
that new directory and choose an unused `--output-dir`. The paths and `xvfb-run`
prefix are specific to the historical Linux workflow; adjust paths or the
display setup for the machine in use.
Provenance records whether tracked files were modified, but it does not preserve
local modifications. The historical workflow trained and evaluated the same checkout; for
an existing run evaluated separately, the recorded revision describes the
evaluator, not necessarily the training code. Seeds and version records support
reproduction in a matching environment; exact results are not guaranteed
across hardware, operating systems, PyTorch versions, or devices. Only load
trusted checkpoints.

## Command-line examples

```bash
python -m src.train --population 100 --generations 50 --seed 12
python -m src.train --timeout 30 --output-dir D:\training-runs
python -m src.main --fps 60 --speed 1.5 --steps-per-frame 4
```

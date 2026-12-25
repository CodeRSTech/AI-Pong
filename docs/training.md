# Training tips

New to AI-Pong? Start with the [quickstart](quickstart.md) and
[first training run](first-training-run.md) before using this guide as a
reference for options, artifacts, and evaluation.

Start a bounded headless run from the repository root:

```bash
python -m src.train --population 20 --generations 1 --validation-games 2
```

The terminal reports the new timestamped run directory under `runs/`. Use
`python -m src.main` for rendered training or `python -m src.tester` to watch
the latest saved elite. All three commands require the project dependencies.

## Command reference

Both training commands accept the options below. Use `--help` for the
authoritative description and argument validation.

| Option | Default | Purpose |
|---|---:|---|
| `--population` | `200` | Individuals per generation; minimum 2. |
| `--generations` | unlimited | Stop after this many generations. |
| `--seed` | `334` | Seed Python, NumPy, and PyTorch. |
| `--timeout` | `12` | Positive generation duration in normal-time seconds. |
| `--output-dir` | `runs` | Root for timestamped run directories. |
| `--fps` | `144` | Base update rate. |
| `--speed` | `2.5` | Update-rate and paddle speed multiplier. |
| `--steps-per-frame` | `15` | Normal-time ticks per rendered update. |
| `--torch-threads` | `1` | PyTorch CPU intra-op threads. |
| `--validation-games` | `2` | Fresh elite-validation scenarios per generation. |
| `--difficulty` | `7.5` | Serve difficulty from 0 to 10. |
| `--fitness` | `score-priority` | Select `score-priority` or `legacy`. |
| `--no-verbose-logs` | off | Disable per-individual and GA lineage artifacts. |

Rendered training additionally accepts `--no-sound`. The tester accepts
`--checkpoint`, `--runs-dir`, `--difficulty`, and `--no-sound`; see
`python -m src.tester --help`.

!!! warning "Checkpoint compatibility"
    Current Python training produces three-output checkpoints. Older
    two-output and 7 → 10 → 5 → 3 Python checkpoints require matching code
    or retraining; the browser demo intentionally uses its separate legacy
    model. Checkpoints cannot resume an evolution run.

## Generation timeout

`TIME_OUT` in `src/variables.py` defaults to 12 seconds per generation. Increase it if players need more time to rally and score. `-1` means no timeout for an interactive `Game`; training commands require a finite positive timeout.

## Population size

The initial population size defaults to 200. Choose another size with `python -m src.train --population 100`. A larger population explores more candidate networks per generation but requires more computation and memory. The GA restores this target size between generations.

## Mutation and selection

Mutation settings are currently code constants rather than CLI options: offspring use a mutation scale of `0.2` and a per-parameter mutation probability of `0.1`, defined in `src/ga/ga_core/constants.py`. The GA's elite factor (`0.1`) and crossover rate (`0.4`) are in `src/ga/ga_core/algorithm.py`. Each run records its seed and settings in `settings.json`, one training row per generation in `metrics.csv`, and validation summaries/scenarios in `validation.csv` and `validation_scenarios.jsonl`.

## Fitness function

Both training commands offer two selectable [fitness functions](fitness.md):
`--fitness score-priority` is the default; pass `--fitness legacy` to select
the previous formula. Run settings record the choice. The score-priority
variant is the current default, but its performance improvement is not yet
established. For example:

```powershell
python -m src.train --population 250 --generations 50 --fitness score-priority
```

## Update rate, speed, and simulation steps

`FPS` is the base update rate; `SPEED` multiplies the Arcade update rate and is also passed to play zones to affect paddle movement. `STEPS_PER_FRAME` (default 15) determines the number of normal-time ticks evaluated on each Arcade update. The approximate tick rate is `FPS × SPEED × STEPS_PER_FRAME` per normal-time second. The per-tick time increment is scaled so `TIME_OUT` remains a normal-time budget, not a number of physical steps.

Shallow trajectories receive independent extra physical steps, up to 5× near horizontal; see [simulation rules](architecture/simulation-rendering.md). Each zone has the same timeout budget but may get a different number of decisions and scoring opportunities. Rendered training, headless training and tester playback use the same fixed normal-time delta; a slow rendered window takes longer in wall-clock time rather than changing the tick budget. Historical timing changes and differing [fitness variants](fitness.md) affect run comparability. `settings.json` records the fast-forward and fitness policies; benchmark provenance records training and evaluation policies. See the [network guide](architecture/neural-network.md) for current checkpoint compatibility.

Headless runs report progress every tenth of each generation, including measured normal-time ticks per second. Fast-forward may increase computation and wall-clock runtime even though it reduces the normal-time budget spent waiting for shallow rallies. `--torch-threads` controls PyTorch's CPU intra-op parallelism and defaults to one thread for these small batched networks.

Rendered `src.main` training and `src.tester` playback use synthesized paddle-hit, wall-bounce, and scoring sounds by default. Use `--no-sound` to mute either rendered command. Headless training does not initialize or play sounds.

Press **N** in either rendered window to hide or show the player dashboard. The
bottom of the panel shows the displayed player's live score, hits, AI total
and left/right movement counts, CPU movement count, and current and best hit
and win streaks. During validation
these belong to the displayed validation player; they are not a population
summary. Movement counts reflect actual position changes, not attempted moves.
The progress bar shows the current game's simulated time against its timeout,
not elapsed wall time. It resets for each validation scenario and labels
selection and other untimed phases without a percentage. Unlimited playback
has no percentage. The dashboard starts visible. Hiding it narrows the window
to the unchanged court and skips dashboard drawing and display-only inference; the setting persists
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

Evaluation itself is headless and uses fixed normal-time ticks. Rendered
training also uses fixed normal-time ticks; identical settings and seeds do
not by themselves guarantee equivalence across environments. For a manually
selected generation, use `checkpoints\p0gen<N>.pt` rather than assuming
`elite_model.pt` is the best model. The [homepage demo](web-demo.md) currently
uses a legacy two-output model and cannot export these new checkpoints.
The [benchmark findings](benchmark-report.md) show how to explain results and
limitations without overstating them.

## Checkpoints

The 7 → 10 → 8 → 3 Python network can play compatible checkpoints with that
architecture. Five-neuron and older two-output checkpoints and population
snapshots cannot load into it; use matching code and environment for historical
playback or train a fresh population. There is no automatic conversion. The
tester may select an incompatible checkpoint by default; use `--checkpoint`
to select a compatible file explicitly.

Each training run creates a timestamped subdirectory under `runs/` (or the path specified with `--output-dir`). It contains `settings.json`, `metrics.csv`, `validation.csv`, `validation_scenarios.jsonl`, `elite_model.pt`, and top-player checkpoints under `checkpoints/`. Score-priority runs also write `fitness_calibration.jsonl`, even with verbose logs disabled. Metrics and the generation checkpoints, including `elite_model.pt`, are saved after fitness ranking and before validation. The elite file is overwritten each generation with that generation's fitness winner; it is not the best-ever model and may not pass validation. Validation records are appended after the entire scenario suite finishes. The [1.4.0 release notes](releases/1.4.0.md#run-directory-and-artifact-formats) describe the original artifact fields and timing; use the [2.0.0 artifact additions](releases/2.0.0.md#commands-and-run-artifacts) and the current telemetry fields below for subsequent changes.

Runs also write `individuals.csv` after fitness ranking and `ga_lineage.jsonl`
and `selection_details.jsonl` after reproduction. Disable these artifacts
with `--no-verbose-logs`; `settings.json` records `verbose_logging`. An
interrupted run can therefore have individual rows without corresponding
completed selection records.

Each `selection_details.jsonl` line connects evaluated players to selection
decisions using their `uid`. It records the selection probability and actual
draw, elite copies and their retention, parent use, removal stages, and the
next population. The summary includes stationary players, score and fitness
distributions, and counts of fresh players and offspring created and retained.
The existing `individuals.csv` contains the complete score and fitness
breakdown. No per-step actions are recorded; these additional records grow
with population size and generation count. `settings.json` identifies the
selection policy.

### Comparing AI and CPU movement

For each evaluated training player, `individuals.csv` records `left_moves`,
`right_moves`, `total_moves`, `cpu_moves`, `normal_ticks`, and
`physical_steps`, along with the generation, rank, UID, and scores. The CPU
count belongs to that player's own play zone. Each completed validation
scenario in `validation_scenarios.jsonl` independently records the same
movement and step fields with its score and scenario settings. Benchmark
scenario output also includes these validation fields.

Both movement counts measure physical decisions where the paddle's position
changed, not attempted actions or distance. In particular, the CPU only
tracks the ball when it is moving toward the CPU; it does not necessarily
move on every step, and even a very small CPU displacement counts as a move.
Compare AI and CPU counts as an empirical activity measure, not equal distance
or proof of skill. A stationary AI may be waiting or pushing against a wall;
the counters do not distinguish these actions.

The configured duration and tick settings determine the approximate
normal-time tick budget. Actual per-zone `physical_steps` can differ because
of trajectory-dependent fast-forwarding, so neither physical steps nor CPU
movement can be predicted exactly from the normal-time budget. The recorded
counts are specific to their game or scenario.

Leave verbose logging enabled to collect per-individual training data:
`--no-verbose-logs` omits `individuals.csv`. Validation scenario movement
remains recorded even when verbose logging is disabled. Older runs may lack
these fields; missing counts cannot be inferred reliably from aggregate
results.

For example, from the repository root in PowerShell, start a separate legacy
run with the same settings used in the recent 200-player investigation:

```powershell
python -m src.main --population 200 --generations 75 --seed 334 --timeout 15 --output-dir runs --fps 144 --speed 2.5 --steps-per-frame 15 --torch-threads 1 --validation-games 2 --difficulty 5 --fitness legacy
```

This command requires the installed project dependencies and opens the
rendered training window. The terminal prints the new timestamped run path;
keep that directory to analyze the results after the process stops.

After a legacy run has stopped, inspect its last ten fully validated
generation winners from the repository root in PowerShell. Replace
`<timestamp>` with the run directory printed during training:

```powershell
python -m scripts.analyze_movement --run-dir "runs\<timestamp>" --stopped-run
```

The command prints JSON containing the source settings, each winner's
AI-to-CPU movement ratio and validation results, and the median of those ten
ratios. It requires verbose training records and validation movement fields;
older or incomplete runs may not contain them. It rejects a zero CPU count
for a selected winner instead of inventing a ratio. The command only reads
the run; `--stopped-run` confirms that the operator stopped training, but
does not lock it. A candidate ratio measures movement counts, not skill or an
optimal target; compare the accompanying scores and validation results.

`individuals.csv` has one row per individual per completed fitness calculation, with zero-based rank. Its exact columns are:

```text
generation,rank,uid,origin,source_uid,parent_1_uid,parent_2_uid,crossover_cut_start,crossover_cut_end,age,player_score,cpu_score,score_gap,score_ratio,player_hits,cpu_hits,hits_ratio,hit_streak,winning_streak,left_moves,right_moves,total_moves,moves_ratio,normal_ticks,physical_steps,serves_total,serves_unsaveable_ai,serves_unsaveable_cpu,cpu_moves,fitness_variant,gap_score,cpu_preference,tie_budget,hits_score,hits_streak_score,move_bonus,movement_baseline_rate,movement_expected_moves,movement_fraction,movement_weight,winning_streak_score,pre_multiplier_sum,score_ratio_multiplier,victory_bonus_multiplier,move_bonus_share,had_negative_pre_multiplier,fitness
```

The decomposition is captured from the fitness calculation and matches the display. Columns not applicable to a variant are empty; `settings.json` and each row identify the variant. Historical rows have a different schema. See [fitness](fitness.md) for formulas and calibration. `normal_ticks` and `physical_steps` distinguish timeout ticks from a zone's fast-forwarded decisions. The initial ball counts as one serve; each unsaveable counter covers only serves directed at that paddle.

For score-priority version 3, `movement_fraction` is actual AI moves divided
by physical steps, `movement_weight` is shared across the generation,
`movement_baseline_rate` is 1, and `movement_expected_moves` is the zone's
physical-step count. Older version 2 rows use `movement_baseline_rate` for
the CPU reference instead; check `settings.json` for the fitness version.
Version 3 calibration JSONL lines contain `generation`, `fitness_version`,
`population_size`, `median_movement_fraction`, `progress_before`,
`progress_after`, `weight_used`, and `weight_next`. This state is not
persisted for exact resume.

Each `ga_lineage.jsonl` object contains these exact top-level fields:

```text
generation,render,fitness_variant,wall_time_seconds,simulated_time_seconds,configured_timeout_seconds,normal_ticks,mean_physical_steps_per_zone,population_size,best_fitness,mean_fitness,median_fitness,min_fitness,mean_move_bonus,negative_pre_multiplier_count,mean_move_bonus_share,mean_moves_ratio,num_elites,elite_uids,elite_copies_added,probabilistic_survivors,culled_count,post_cull_size,post_repopulate_fresh_uids,mating_pool_size,mating_pool_unique_uids,mating_pool_uids,mating_pool_unique_sources,matings,mutation_scale,mutation_probability,dropped_before_next_gen_uids,next_gen_origin_counts,next_gen_unique_lineage_count
```

`wall_time_seconds` measures generation gameplay, excluding validation and reproduction. The two legacy pre-multiplier summary fields are `null` for score-priority runs. `elite_copies_added` entries have `uid` and `source_uid`; `probabilistic_survivors` entries have `uid`, `rank`, `fitness`, `favourable_factor`, and `was_already_elite`. `matings` entries have `parent_1_uid`, `parent_2_uid`, `parent_1_source_uid`, `parent_2_source_uid`, `is_clone_self_cross`, `cut_points`, `child_1_uid`, and `child_2_uid`. `cut_points` holds the two actual intervals, one per reciprocal child, in child order. Dropped IDs include both repopulation truncation and replacement by offspring. Origin counts use `elite_clone`, `survivor`, `offspring`, and `fresh_random`; unique lineage counts use the immediate source ID where present, otherwise the individual's ID. UUIDs are tracking identities, not reproducible seed-derived values.

## Serve geometry and reachability

Training, validation, and tester playback share a direction-specific serve
sampler. Set `DIFFICULTY` in `src/variables.py` or pass `--difficulty` to
`python -m src.main`, `python -m src.train`, or `python -m src.tester`. It
accepts finite real values from 0 to 10, including fractional values; higher
values mean harder serves and less ideal reaction slack.

| Difficulty | Requested fraction of minimum flight time reserved as slack |
|---|---|
| `0` | 100% |
| `7.5` (default) | 25% |
| `10` | 0% |

The requested fraction is `1 - difficulty / 10`. For each direction the solver
uses the far-court band and the fastest possible vertical velocity to find
ideal reflected landing points reachable from **every** legal starting paddle
center using the remaining fraction of that minimum flight time. It uses the
slower of the AI cap `max(2, speed)` and CPU cap `speed`, plus the paddle and
ball half-widths. Larger requested slack narrows the y band toward the far
collision plane and narrows the permitted landing interval. The recorded
`x_min` and `x_max` are enclosing wall-margin bounds, not an independently
sampled rectangle: horizontal velocity remains uniformly sampled from 12% to
32% of ball speed with either sign, and initial x is chosen by inverting a
safe reflected landing. Position and velocity are therefore correlated.
Validation scenarios record the complete initial velocity.

If the requested slack exceeds what the court and speeds allow, it is clamped
to the maximum achievable ideal fraction, and the run reports the clamp.
`settings.json` records requested `spawn.difficulty` and
`spawn.serve_forgiveness`, direction-specific
`effective_serve_forgiveness` and bounds, and `variables.DIFFICULTY`.
Geometries that cannot meet even zero slack in this conservative model are
rejected with an error. Tester playback loads the run's saved difficulty unless
an explicit `--difficulty` overrides it.

The calculation assumes continuous arrival, ideal wall reflections and a
paddle able to move directly at its speed cap. Actual discrete wall and
collision handling, CPU tracking, and AI decisions differ. It does **not**
guarantee real interceptions, zero observed unsaveable serves, or CPU
shutouts. The `individuals.csv` unsaveable counters continue to evaluate each
actual receiving paddle position using the original ideal physical-speed
test without reaction slack; they are not observed misses.

The previous `--target-unsaveable-rate` option and
`target_unsaveable_rate` Python arguments have been removed; there is no
equivalent direct conversion, so select a difficulty instead. Benchmarking
new runs uses their recorded difficulty. For older runs, benchmarking uses the
current default and warns that serve policies differ; provenance records the
evaluation policy. Seeded scenarios and resulting scores are not directly
comparable across the policy change, but checkpoint shapes are unchanged.

Run `python -m src.tester` to load the newest run directory containing an elite checkpoint, or specify a file with `python -m src.tester --checkpoint path\to\model.pt`. The viewer also accepts `--runs-dir` to change the default search root (`runs`). Existing checkpoints are not used to resume evolution: each training invocation creates a fresh population and a new run directory.

The tester reads `settings.json` beside the run's `elite_model.pt` or above
its `checkpoints` directory. It restores FPS, speed, steps per frame, court
dimensions, paddle width and difficulty. An explicit `--difficulty` overrides
the saved value and logs a warning if they differ. If the file or a setting is
missing, the tester warns and uses the current default for that setting;
malformed or invalid settings cause an error. Playback remains unlimited
instead of using the training timeout.

Matching settings and fixed steps do not reproduce a training game by
themselves: initial states, random streams, code versions and environments
also affect trajectories.

## Validation target

???+ tip "Use a larger validation suite for assessment"
    Use `--validation-games 20` or more when assessing an elite's reliability.
    The default of 2 is for quick feedback; a green indicator from such a
    small suite is not robust evidence. Larger suites take longer, especially
    when rendered, and cannot guarantee performance on every scenario.

```console
python -m src.main --validation-games 20
python -m src.train --validation-games 20
```

Every generation's elite is tested in 2 fresh scenarios by default in both training modes. Use `--validation-games 20` (or another positive count) for a larger suite. Ball and paddle positions and ball direction vary, and game duration ranges from 6–18 seconds. Both paddles use the training `PADDLE_WIDTH` setting (80 pixels by default); edit `src/variables.py` to change it for new runs. Tester playback uses the saved width when available. The target remains at least 95% wins and 90% CPU shutouts. With 2 games, both must be wins and CPU shutouts, and the small sample provides limited evidence of reliability. Reaching the target is recorded and shown in green in the rendered `src.main` window; validation is informational and does not affect fitness ranking or selection.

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

??? info "Historical hosted artifact layout"
    Previously downloaded `headless-benchmark-...` artifacts use this layout.
    Local evaluation writes the contents of `results/` directly to the
    specified output directory; it does not create workflow logs.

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

```powershell
python -m src.train --population 100 --generations 50 --seed 12
python -m src.train --timeout 30 --output-dir D:\training-runs
python -m src.main --fps 60 --speed 1.5 --steps-per-frame 4
```

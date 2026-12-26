# Checkpoints, artifacts, and telemetry

After a run, start with the timestamped directory printed in the terminal.
Use it to find the latest elite, inspect the run's records, or play a
compatible checkpoint. Checkpoints do not resume evolution. For assessing a
winner rather than just watching it, see [validation and benchmarking](evaluation.md).

## Checkpoints

The 7 → 10 → 8 → 3 Python network plays compatible checkpoints with that
architecture. Five-neuron and older two-output checkpoints and population
snapshots cannot load into it. There is no automatic conversion: use matching
code and environment for historical playback or train a fresh population.
The tester may select an incompatible checkpoint by default; use `--checkpoint`
to select a compatible file explicitly.

Each run creates a timestamped subdirectory under `runs/`, or the root
specified with `--output-dir`. Look there for:

- `settings.json` and `metrics.csv`: settings and generation metrics.
- `validation.csv` and `validation_scenarios.jsonl`: validation summaries
  and individual scenarios for the combined-fitness winner.
- `validation_pool.jsonl`: each tested player's raw fitness, bonus, combined
  selection fitness, and complete scenario results.
- `elite_model.pt` and top-player checkpoints under `checkpoints/`: saved
  models.
- `fitness_calibration.jsonl`: score-priority calibration, written even
  with verbose logging disabled.

Metrics and generation checkpoints, including `elite_model.pt`, are saved
after the pooled validation suite and combined-fitness ranking. An interrupted
suite does not apply partial results or produce a new generation checkpoint.
The elite file is overwritten with each generation's combined-fitness winner;
it is not the best-ever model and may not meet the validation target.

??? info "Historical artifact formats"
    The [1.4.0 release notes](../releases/1.4.0.md#run-directory-and-artifact-formats)
    describe the original artifact fields and timing. For subsequent changes,
    see the [2.0.0 artifact additions](../releases/2.0.0.md#commands-and-run-artifacts)
    and the current telemetry fields below.

Runs also write `individuals.csv` after fitness ranking and `ga_lineage.jsonl`
and `selection_details.jsonl` after reproduction. Disable these artifacts
with `--no-verbose-logs`; `settings.json` records `verbose_logging`. An
interrupted run can therefore have individual rows without corresponding
completed selection records.

The additional records grow with population size and generation count; they
do not record per-step actions. `settings.json` identifies the selection
policy.

??? info "What selection records contain"
    Each `selection_details.jsonl` line connects evaluated players to
    selection decisions using their `uid`. It records the selection
    probability and actual draw, elite copies and their retention, parent
    use, removal stages, and the next population. The summary includes
    stationary players, score and fitness distributions, and counts of
    fresh players and offspring created and retained. `individuals.csv`
    contains the training fitness breakdown in `fitness`, plus
    `validation_bonus` and the combined `selection_fitness`.

### Comparing AI and CPU movement

To compare activity, inspect the movement counts for each player and their
own CPU opponent. For each evaluated training player, `individuals.csv` records `left_moves`,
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
for a selected winner instead of inventing a ratio.

The command only reads the run; `--stopped-run` confirms that the operator
stopped training, but does not lock it. A candidate ratio measures movement
counts, not skill or an optimal target; compare the accompanying scores and
validation results.

??? info "Detailed telemetry schemas"
    `individuals.csv` has one row per individual per completed fitness calculation, with zero-based rank. Its exact columns are:

    ```text
    generation,rank,uid,origin,source_uid,parent_1_uid,parent_2_uid,crossover_cut_start,crossover_cut_end,age,player_score,cpu_score,score_gap,score_ratio,player_hits,cpu_hits,hits_ratio,hit_streak,winning_streak,left_moves,right_moves,total_moves,moves_ratio,normal_ticks,physical_steps,serves_total,serves_unsaveable_ai,serves_unsaveable_cpu,cpu_moves,fitness_variant,gap_score,cpu_preference,tie_budget,hits_score,hits_streak_score,move_bonus,movement_baseline_rate,movement_expected_moves,movement_fraction,movement_weight,winning_streak_score,pre_multiplier_sum,score_ratio_multiplier,victory_bonus_multiplier,move_bonus_share,had_negative_pre_multiplier,fitness,validation_bonus,selection_fitness
    ```

    The decomposition is captured from the fitness calculation and matches the display. Columns not applicable to a variant are empty; `settings.json` and each row identify the variant. Historical rows have a different schema. See [fitness](../fitness.md) for formulas and calibration. `normal_ticks` and `physical_steps` distinguish timeout ticks from a zone's fast-forwarded decisions. The initial ball counts as one serve; each unsaveable counter covers only serves directed at that paddle.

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

## Tester playback

With the project dependencies installed, run this from the repository root to
watch the newest run directory containing an elite checkpoint:

```powershell
python -m src.tester
```

To select a compatible checkpoint explicitly, replace the path below with
your file:

```powershell
python -m src.tester --checkpoint path\to\model.pt
```

The viewer also accepts `--runs-dir` to change its default search root
(`runs`). Existing checkpoints are not used to resume evolution: each
training invocation creates a fresh population and a new run directory.

The tester reads `settings.json` beside the run's `elite_model.pt` or above
its `checkpoints` directory. It restores FPS, speed, steps per frame, court
dimensions, paddle width and difficulty. An explicit `--difficulty` overrides
the saved value and logs a warning if they differ. The tester uses the current
CPU behavior, so playback of an older checkpoint may differ even when its
saved difficulty is restored. Use `--paddle-width` to
override the saved width for both paddles without changing the settings file:

```powershell
python -m src.tester --checkpoint path\to\model.pt --paddle-width 140
```

Width must be positive and no greater than the court width. A changed width
affects both players and the serve geometry; it does not guarantee fewer
losses. The tester warns when an override differs from the saved width.

If the file or a setting is missing, the tester warns and uses the current
default for that setting; malformed or invalid settings cause an error.
Playback remains unlimited instead of using the training timeout.

Matching settings and fixed steps do not reproduce a training game by
themselves: initial states, random streams, code versions and environments
also affect trajectories.


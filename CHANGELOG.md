# Changelog

Notable project changes are recorded here. This changelog may not include every change.

## Unreleased

### Changed

- Rework the homepage around a paddle decision, selection and a one-generation
  quickstart. Add the Author Portfolio link to the footer.
- Limit browser demo returns to four wall hits per crossing and keep paddle
  decisions at a steady rate on steep shots. Python training is unchanged.
- Make `--difficulty` affect CPU reaction after inbound wall bounces as well as
  serve difficulty. CPU speed is unchanged across difficulties; reaction time
  scales with remaining ball flight instead of a fixed pause. Older checkpoints
  will likely dominate the CPU since CPU was rather quick.
- Refresh the documentation with Zensical's modern theme and project branding,
  while retaining the existing API reference URLs and a MkDocs fallback.
  Zensical requires Python 3.11 or newer; MkDocs remains available on 3.10.

## 2.3.0 - 2026-12-26

See the [2.3.0 release notes](docs/releases/2.3.0.md) for migration guidance,
training and playback changes, and compatibility details.

### Added

- Add a tester paddle-width override for both paddles and a keyboard toggle
  for its court score.
- Document suspected training-throughput bottlenecks and a profiling recipe
  in a new Training performance development page. The findings come from code
  analysis and have not yet been confirmed with a profiler.
- Record detailed per-player selection outcomes and generation summaries to
  help investigate stationary players and population turnover.
- Show live scores, hits, moves and streaks for the displayed player in the
  rendered network panel.
- Rename the rendered panel to Player Dashboard and show progress for each
  timed training game and validation scenario.
- Show the displayed CPU's movement count and record AI and CPU movement and
  step counts for each validation scenario, including when verbose logs are
  disabled. Earlier scenario records do not contain these fields.
- Add a read-only movement analysis command that reports the median AI-to-CPU
  movement ratio for the last ten validated legacy-generation winners.

- Add the Umami analytics tracker to the GitHub Pages homepage and the MkDocs
  site.

### Fixed

- Match tester playback's fixed simulation timing and saved run settings to
  training, while keeping playback unlimited and allowing difficulty overrides.
- Reduce intermittent GitHub Pages deployment failures by separating artifact
  upload and deployment into dependent jobs.

### Changed

- Test the top 10% of each generation together and give wins and CPU
  shutouts a bounded influence on breeding and the selected checkpoint.
- Make the centered tester score translucent.
- Align the dashed court divider with the horizontal midway line.
- Replace the flashing action label with a steady player-colored highlight.
- Explain fitness with a worked example and optional formula details.
- Split the training reference into focused guides and explain the
  architecture through the journey from one decision to a generation.
- Reorganize the documentation around reader goals and add a guided
  quickstart and first-training walkthrough for new users.
- Retained the 7 → 10 → 8 → 3 Python network after a five-neuron experiment.
  Five-neuron checkpoints and population snapshots require matching code or
  retraining; compatible eight-neuron checkpoints remain usable. Added a guide
  to changing the network architecture. The browser model is unchanged.
- Organized the genetic algorithm entry point into the `src.ga.ga_core` package;
  existing `GeneticAlgorithm` imports remain available.
- Python player scores, fitness details, and validation results now expose
  typed attributes instead of dictionary keys; `as_dict()` preserves their
  serialized fields. Run artifacts and version-one population snapshot record
  schemas remain compatible with matching network shapes.
- Separated Arcade presentation, simulation helpers, crossover, trace
  validation, and benchmark artifact handling into focused modules.
- Added `--fitness score-priority`, now the default for CLI and Python
  training. Version 3 replaces the previous CPU-calibrated movement tie-breaker
  with an experimental physical-step movement reward that tapers with
  population activity; movement can outweigh score differences.
  `--fitness legacy` is unchanged. Settings identify the fitness version,
  calibration telemetry has a new schema, and fitness values across versions
  are not comparable. Checkpoint shapes are unchanged; improved performance
  is not established.
- Rendered training now uses the same fixed simulation timestep as headless
  training and validation. Slow rendering may take longer in wall-clock time.
- Replaced the estimated 1% unsaveable-serve target with `DIFFICULTY`
  (`--difficulty`, default `7.5`), which sets idealized reaction slack for
  shared training, validation, and tester serves. The idealized model is not a
  guarantee of actual interceptions or shutouts. Settings record the requested
  and effective slack; extreme geometries may clamp it or be rejected.
- Removed `--target-unsaveable-rate` and the `target_unsaveable_rate` Python
  arguments; select a difficulty instead. Historical benchmark runs use the
  new default with a warning and are not directly comparable. Validation
  scenarios now include ball velocity; seeded scenarios change, but network
  checkpoint shapes are unchanged.
- Updated documentation for current commands, compatibility, and workflows,
  with clearer navigation and focused Material callouts.

## 2.0.0 - 2026-12-14

This version records the accumulated changes since 1.4.0, not just the most
recent commits. See the [2.0.0 release notes](docs/releases/2.0.0.md) for
migration guidance, current CLI and artifact references, and limitations.

### Breaking changes

- Changed the Python network from `7 -> 8 -> 6 -> 2`, through an intermediate
  `7 -> 10 -> 8 -> 2`, to `7 -> 10 -> 8 -> 3` with Left/Stay/Right outputs.
  Older two-output Python checkpoints require retraining; they cannot be
  converted by renaming files or resuming evolution.
- Changed `IndividualPlayer.apply_move` to accept three action flags and
  `EliteValidator` to accept a fixed `paddle_width` instead of
  `paddle_width_range`.
- Changed collision response, shallow-trajectory timing, fitness scaling,
  validation widths, and serve sampling. Historical scores and seeded
  scenarios are not directly comparable with current runs.

### Added

- A watch-only browser Pong demo, bundled legacy model, deterministic JSON
  exporter, browser/PyTorch parity coverage, and reduced-motion handling.
  The browser and exporter still use two outputs, not the current Python model.
- Per-individual fitness/movement/serve telemetry and GA lineage artifacts,
  enabled by default; `--no-verbose-logs` disables those additional logs.
- Geometry-derived serve bounds, reachability estimates and counters, and
  `--target-unsaveable-rate` (default `0.01`) shared by training and validation.
- Local fixed-suite checkpoint benchmarking, stopped rendered-run prefix
  evaluation, checkpoint diagnostics, and evidence/provenance reports.
- Source-driven network/crossover SVGs, shared crossover masks and labels,
  deterministic gameplay traces, and Manim scene foundations. A scene-render
  CLI is not yet delivered.
- A richer network panel showing signed weights, signal opacity and effective
  actions; **N** hides/shows it in rendered training and tester playback.

### Changed

- Added per-zone shallow-trajectory fast-forward, up to 5x near horizontal,
  with normal-time versus physical-step tracking and recorded policy metadata.
- Made the shutout victory multiplier proportional to the player's score.
- Fixed validation paddle width to the configured training width (80 pixels
  by default), rather than randomly sampling 50-120 pixels.
- Expanded run settings with spawn calibration, fast-forward policy and
  logging configuration, while retaining fitness-before-validation saves.
- Reworked the homepage, branding, MkDocs theme/navigation, architecture and
  development guides, source-generated API reference, and Pages deployment.
- Separated documentation-only dependencies, updated dependency constraints
  and CI tooling, and expanded platform-aware regression coverage.

### Fixed

- Replaced asymmetric floor-divided paddle steering with continuous signed
  steering and separated paddle contacts to prevent repeated overlap hits.
  The browser simulation received the corresponding physics fixes.
- Improved documentation deployment, generated-diagram consistency, browser
  test compatibility, and Windows handling of Bash-only deployment tests.

### Removed

- Removed the hosted **Headless benchmark** workflow to prevent accidental
  billing. The local evaluator and historical benchmark evidence remain.
- Removed obsolete embedded animation assets; retained trace capture and scene
  definitions without claiming a complete animation-rendering pipeline.

## 1.4.0

See the [1.4.0 release notes](docs/releases/1.4.0.md) for CLI details, artifact
schemas and save timing, migration guidance, and known limitations.

### Training and reproducibility

- Added separate rendered (`python -m src.main`) and headless
  (`python -m src.train`) training commands with population, generation,
  random-seed, timeout, output-directory, simulation-rate, CPU-thread, and
  validation-suite options.
- Created timestamped per-run directories containing the run configuration,
  generation metrics, validation summaries and scenarios, the current
  generation's fitness winner, and the top two generation checkpoints.
- Added periodic headless progress reports and explicit newest-run or
  `--checkpoint` selection in `src.tester`.
- Seeded Python, NumPy, and PyTorch training randomness; validation scenarios
  are generated per generation and evaluation restores the training RNG state
  before selection and reproduction.
- Documented that each invocation starts a fresh population: run artifacts are
  for inspection and model playback, not a full evolution-resume snapshot.

### Genetic algorithm and simulation

- Corrected crossover inheritance to copy selected contiguous neuron rows and
  their outgoing weights, with architecture checks and a non-empty interval
  selected between distinct cut points.
- Made simulation steps per rendered frame configurable and retained batched
  PyTorch population inference; fitness calculation and rendered validation
  advance in bounded batches to keep the window responsive.
- Added randomized, fixed-step elite validation with win/shutout rates,
  per-scenario results, and a non-stopping success indicator.
- Defaulted validation to 2 scenarios in both training modes for faster feedback;
  `--validation-games` selects a larger suite. The unchanged 95% win/90% shutout
  targets require two wins and two shutouts at the default count; this small
  sample is not strong evidence of reliability.

### Rendered experience and lifecycle

- Refreshed the court, paddle contrast, ball visibility, and neural-network
  panel with a higher-contrast visual palette.
- Added generated, rate-limited paddle-hit, wall-bounce, and scoring tones to
  rendered play; `--no-sound` disables them.
- Kept rendered training in one Arcade window through gameplay, fitness and
  checkpoints, visible elite validation, selection, crossover, mutation, and
  the next generation; window close cancels future transitions.

### Project maintenance and documentation

- Added package metadata, development/docs extras, pytest and Ruff settings,
  CI, Dependabot, issue and pull-request templates, and contributor guidance.
- Added the MkDocs documentation site and GitHub Pages deployment workflow,
  with architecture, fitness, coordinate, training, and roadmap guides.
- Expanded automated coverage for simulation, training, validation, artifacts,
  crossover, audio, and the continuous rendered lifecycle.

## 1.3.0

- Migrated from Pygame to Arcade.
- Replaced the NumPy perceptron with a PyTorch neural network and updated the network structure and fitness function.
- Added a visual representation of the neural network to the UI.
- Added borders to the ball and paddles.
- Batched inference across the population for improved performance.
- Displayed only the elite player's play zone and added configurable frame skipping.

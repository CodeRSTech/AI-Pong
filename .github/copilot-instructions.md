# Copilot coding agent instructions for AI-Pong

AI-Pong evolves a population of small PyTorch neural networks with a genetic
algorithm to play Pong, rendered with Arcade. Read this before making changes.

## Repository layout

- `src/` — the application package.
  - `main.py` / `train.py` / `tester.py` — entry points: rendered training,
    headless training, and elite playback (`python -m src.<name>`).
  - `ga/` — `ga_core/` (training orchestration, evolution, telemetry, and
    artifacts), `crossover.py` (network crossover), `network.py` (`NeuralNet`,
    `BatchedPopulationBrain`), `player.py` and `player_state.py` (players and
    typed scores), `activations.py` (activation-name metadata),
    `population_snapshot.py` (versioned population checkpoints),
    `random_state.py` (capturable/restorable RNG state), and `validation.py` /
    `validation_state.py` (elite validation and its records).
  - `ga/ga_core/` — `algorithm.py` (GA lifecycle), `evolution.py`
    (selection/crossover/offspring), `configuration.py`, `constants.py`,
    `artifacts.py`, `gameplay.py`, `rendered.py`, `telemetry.py`, and
    `telemetry_records.py`.
  - `components/` — Arcade game entities (`ball.py`, `paddle.py`,
    `playzone.py`, `rectangle.py`, `geometry.py`, `colors.py`), drawing,
    physics, entity-event, and ideal-reachability-aware serve helpers
    (`drawing.py`, `physics.py`, `events.py`, `serves.py`).
  - `game.py` — `Game`: owns play zones, batches observations/actions each
    step, and drives the rendered and headless update loops;
    `presentation.py` owns the Arcade window and dashboard.
  - `audio.py`, `fast_forward.py`, `timing.py`, `training_cli.py`, and
    `training_phase.py` — generated gameplay audio, fast-forward scheduling,
    shared timing calculations, shared training CLI support, and training phase
    labels.
  - `variables.py` — global tunables (`WIDTH`, `HEIGHT`, `FPS`, `TIME_OUT`,
    `SPEED`, `STEPS_PER_FRAME`, `PANEL_WIDTH`, `DIFFICULTY`).
  - `utils/` — numerical helpers, the loguru wrapper, and compatibility
    exports for historical `functions.py` imports.
- `runs/` — generated timestamped training artifacts under the working
  directory used for the training command (normally the repository root);
  `src/runs/` contains older or locally generated artifacts and is not the
  source package layout.
- `src/elite_model.pt` — repository legacy playback checkpoint; it is a
  generated model artifact, not source code.
- `scripts/` — standalone CLI/tooling modules run with `python -m
  scripts.<name>`: `generate_diagrams.py` (regenerates committed SVGs in
  `docs/images/`), `export_web_model.py` (exports a checkpoint to
  `assets/model.json` for the browser demo), `capture_gameplay_trace.py` /
  `gameplay_trace.py` (deterministic gameplay-trace capture;
  `gameplay_trace_validation.py` validates traces), `benchmark_training.py`
  and `benchmark_artifacts.py` (benchmarking and artifact handling),
  `diagnose_checkpoints.py` (seeded checkpoint diagnosis),
  `analyze_movement.py` (legacy winner movement analysis),
  `gameplay_scenes.py` (Manim scene definitions — no CLI render entry point
  exists yet), `docs_reference.py` (MkDocs hook and API-page generator),
  and `zensical_docs.py` (Zensical build and live-preview adapter).
- `tests/` — pytest suite, one file per area; `conftest.py` seeds Python,
  NumPy, and PyTorch RNGs before every test.
- `docs/` — Zensical documentation site with a MkDocs fallback. `docs/architecture/` and
  `docs/development/` are split into topic pages; keep `mkdocs.yml`'s `nav`
  in sync with any page you add, move, or rename.
- `index.html` + `assets/` — the static GitHub Pages homepage with the
  in-browser model demo (separate from the docs site, deployed together).

## Conventions to follow

- Python 3.10+. Formatting/linting is `ruff check .` with `line-length = 120`
  (`pyproject.toml`); the configured rule set (`E9, F63, F7, F82`) catches
  syntax and undefined-name errors, not general style.
- Dependencies: runtime deps are in `requirements.txt` and
  `pyproject.toml[project.dependencies]`; development extras
  (`pytest`, `pytest-cov`, `ruff`) are the `dev` extra; docs-build-only
  dependencies live in `requirements-docs.txt` (mirrored by the `docs` extra
  in `pyproject.toml`) and are installed separately from the runtime
  dependencies in CI and the Pages deploy workflow — do not merge them back
  into `requirements.txt`.
- Guard public entry points explicitly: raise `ValueError`/`RuntimeError`
  with a descriptive message for invalid arguments or empty/invalid state
  instead of letting an error surface deep in a computation. See
  `docs/development/defensive-guards.md` for the existing pattern and where
  it is used (`game.py`, `ga/ga_core/algorithm.py`, `ga/validation.py`,
  `ga/crossover.py`, `scripts/export_web_model.py`,
  `scripts/docs_reference.py`).
- Generated artifacts are committed, not built on demand: `docs/images/*.svg`
  (from `scripts/generate_diagrams.py`) and `assets/model.json` (from
  `scripts/export_web_model.py`). Regenerate affected diagrams when their
  network/crossover inputs change, and the browser model when its exported
  checkpoint or export logic changes. Preserve the browser's legacy model
  contract rather than assuming it matches the current Python network.
- Simulation uses a y-down coordinate system (see `docs/coordinates.md`);
  Arcade rendering flips y for display only. Keep collision/physics code in
  simulation coordinates.
- Mutation, crossover, elite, and similar GA tuning values are implementation
  constants in `src/ga/ga_core/constants.py` and `src/ga/ga_core/algorithm.py`,
  not CLI options — don't add CLI flags for them without discussion.

## Code design

- Apply DRY and the single-responsibility principle pragmatically. Follow the
  [Zen of Python](https://peps.python.org/pep-0020/): prefer explicit, readable
  solutions, clear ownership, and straightforward control flow. Extract shared
  logic when it represents the same responsibility and contract; avoid
  speculative abstractions or forcing one class per file.
- Use typed records for shared, fixed-shape domain state and named constants or
  enums for repeated domain values. Keep mappings for dynamic data and
  serialization boundaries, and preserve external field names and values.
  Annotate public interfaces with useful types.
- Keep simulation and domain logic separate from presentation. When
  refactoring, preserve RNG draw order, persisted formats, and observable
  behavior unless a change is intentional, documented, and tested.

For example, player scores expose attributes internally, retain established
field names when serialized, and use a named fitness variant:

```python
from src.ga.player_state import FitnessVariant, PlayerScores

scores = PlayerScores(player=2, cpu=1)
variant = FitnessVariant.LEGACY.value
serialized_scores = scores.as_dict()  # Uses existing keys such as "Player".
```

## Document as you go

Document new and materially changed code and tests alongside the implementation,
and keep related user-facing documentation in sync. Prefer clear names and
small, cohesive functions; explain intent and non-obvious decisions rather
than repeating what the code already says. Do not require a documentation
sweep of untouched existing code.

| Area | Standard |
|---|---|
| Readability | Use descriptive names, explicit contracts, and cohesive functions; avoid unexplained constants and deeply nested logic. |
| Docstrings | Give every new or materially changed method at least a one-line summary. Document public modules, classes, and functions; describe relevant arguments, results, side effects, and errors. Give large or complex classes and modules fuller responsibility and contract descriptions. |
| Comments | Encourage focused line or block comments that clarify non-obvious intent, mathematical derivations, assumptions, and invariants; keep them accurate and avoid restating the code. |
| Tests | Use descriptive test names and document important scenarios, fixtures, and expected behavior where they are not obvious. |
| User documentation | Update CLI help, relevant guides, and the Unreleased changelog with behavior and compatibility changes. |

For example, explain an invariant rather than narrating assignments:

```python
# Validation seeds its scenarios independently so selection sees the
# same RNG stream whether or not a validation suite has run.
```

### Docstrings and the generated API reference

The API reference is generated from `src/` docstrings by mkdocstrings. Use
Google-style docstrings, as configured in `mkdocs.yml`; provide types in
signatures or documented parameters so Griffe can resolve them. Use
`Args`, `Returns`, and `Raises` sections when relevant, rather than adding
empty sections. Material admonitions work inside docstrings: use a blank line
before the admonition and indent its body four spaces. Choose a descriptive
title and use a callout only when it clarifies a distinct concern.

```python
def normalized_x(x: float, width: float) -> float:
    """Express a horizontal position as a fraction of court width.

    !!! note "Simulation coordinates"
        Positions use the simulation's coordinate system, not Arcade's.

    Args:
        x: Horizontal position in simulation coordinates.
        width: Positive width of the play area.

    Returns:
        The position divided by the court width.

    Raises:
        ValueError: If width is not positive.
    """
    if width <= 0:
        raise ValueError("width must be positive.")
    return x / width
```

Use `!!!` for visible notes and essential warnings, `???+` for initially open
collapsible details, and `???` for optional initially closed details. Keep
critical warnings visible; ordinary explanations do not need callouts.

## Running checks before committing

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest --cov=src --cov-report=term-missing
```

If you change documentation, `mkdocs.yml`, navigation, or public Python
docstrings/types used by the API reference, run both strict docs builds
(requires `requirements-docs.txt` and Python 3.11+ for Zensical). Treat every Zensical/MkDocs/mkdocstrings/Griffe
warning as a failure: fix malformed docstrings, missing documented parameter
types, broken links, and navigation warnings instead of suppressing or
discounting them as pre-existing. Use a separate output directory so a local
preview server's files are not disturbed. CI also runs a strict docs build:

```bash
python -m pip install -r requirements-docs.txt
python -m scripts.zensical_docs build --output-dir /tmp/zensical-site
mkdocs build --strict --site-dir /tmp/mkdocs-site
```

Some tests are platform-gated and will skip rather than fail: the deployment
script tests (`tests/test_docs_deployment*.py`) require Bash and skip on
Windows; browser-parity tests (`tests/test_web_demo.py`) skip when no
Chromium-family browser is available. CI (`.github/workflows/ci.yml`) runs
the full test matrix (Ubuntu + Windows, Python 3.10 + 3.12) plus a `docs`
job; `.github/workflows/docs.yml` builds and deploys the Zensical site and the
static homepage to GitHub Pages on pushes to `main`.

## Documentation

Update the relevant guide under `docs/` alongside any user-facing or
CLI-affecting change — see `docs/development/documentation-style.md` for this
repository's documentation conventions (admonitions, tables, stable heading
anchors, labeling planned-vs-implemented features honestly). Headings are
linked to from `README.md` and other docs pages by exact anchor text; update
every link if you reword or move a heading.

Make documentation useful for quick lookup: use descriptive headings, concise
paragraphs, tables where appropriate, and copy-pasteable examples with their
prerequisites, shell, and any placeholders identified. For MkDocs pages,
consider Material admonitions for distinct notes, warnings, recommendations,
and optional detail. Choose the type by intent, not decoration: `!!!` is
always visible, `???+` is collapsible and initially open, and `???` is
initially closed. Give callouts descriptive titles, keep essential warnings
visible, and leave ordinary narrative in prose.

## Changelog and releases

- Update `CHANGELOG.md` under `Unreleased` in the same change as notable
  features, user-facing behavior/CLI/default changes, fixes, compatibility
  breaks, or removals. Updating a detailed guide does not replace a changelog
  entry. Summarize the user impact, not each commit.
- Routine non-notable work (for example, typo-only edits or tests with no
  behavior change) may omit an entry; explain the exemption in the PR.
  Replace "No unreleased changes." when adding the first entry.
- Do not bump the package version for every change. During an explicitly
  requested release update, choose the version deliberately, promote
  Unreleased entries, and synchronize `pyproject.toml`, `CHANGELOG.md`, the
  new `docs/releases/<version>.md`, `mkdocs.yml` navigation, and current-release
  links in the README, homepage, and docs landing pages.
- Call out checkpoint/API incompatibilities and migration steps. Distinguish
  current Python behavior from the legacy browser model and current tooling
  from removed workflows. Preserve historical release URLs and content;
  annotate later changes rather than rewriting history.
- Check release consistency in the final diff. These instructions and the
  PR checklist are not CI enforcement, and a version update does not authorize
  tagging, publishing, committing, or pushing.

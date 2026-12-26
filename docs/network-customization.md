# Changing the network architecture

The Python player's network is defined in
`IndividualPlayer.create_neural_net()` in `src/ga/player.py`. There is no
architecture command-line option. The current model is **7 → 10 → 8 → 3**:
seven observations, two hidden layers, and three actions. This guide covers
changing hidden layers while preserving the input and action contracts.
For the network's behavior, see the [neural network overview](architecture/neural-network.md).

## 1. Preserve existing models and plan the change

Keep the original source revision, environment, checkpoints, population
snapshots, and run evidence before experimenting. A change to layer widths or
count changes parameter shapes: incompatible checkpoints and snapshots cannot
be loaded automatically, and there is no conversion or training-resume
facility. Use matching code for historical playback or train a fresh population.
The tester selects the newest run by default, not the newest *compatible*
checkpoint; use `--checkpoint` to choose one explicitly.

!!! warning "Matching shapes are not enough"
    Checkpoints store weights, not the activation functions or observation
    and action semantics. Changing those while retaining the same shapes can
    load without an error but produce a different policy. Keep the matching
    source revision and settings; do not assume successful loading proves
    behavioral compatibility.

Record the architecture and source revision alongside each run. Run
`settings.json` records training settings but does not record network
architecture.

## 2. Edit the model

Each `add_layer(input_size, output_size, activation=...)` connects one
fully connected layer. Adjacent dimensions must agree. For example, to try
**7 → 10 → 5 → 3**, replace the three calls inside `create_neural_net()` with:

```python
self.neural_net.add_layer(7, 10, activation="tanh")
self.neural_net.add_layer(10, 5, activation="relu")
self.neural_net.add_layer(5, 3, activation="binary")
```

This is an example, not the current configuration. `tanh` and `relu` select
their corresponding activations; `binary` selects sigmoid, whose outputs are
thresholded strictly above 0.5. Keep the final sigmoid and three outputs in
Left, Stay, Right order for the existing action handling. Available
activations are defined in `NeuralNet.add_layer()` in `src/ga/network.py`.
Adding a new activation requires updating batched inference in
`BatchedPopulationBrain`, activation metadata in `src/ga/activations.py`,
trace validation/inference, and their tests; otherwise single-player and
batched behavior or generated artifacts may disagree.

Keep seven inputs and three outputs unless deliberately changing the wider
simulation contract. Changing either also requires coordinating observation
construction and labels in `src/ga/player.py`, the batch input buffers and
action dispatch in `src/game.py`, dashboard labels and action display,
validation, trace tooling, diagrams, and their tests. This is a broader
behavior and compatibility change, not just an `add_layer` edit.

## 3. Update dependent surfaces

- Update `_PongWindow.network_fallback_architecture` in `src/presentation.py`
  to match the model. The dashboard normally reads the live network, but uses
  this fallback when it cannot.
- Review shape-specific checkpoint errors in `NeuralNet.load_weights()`.
  Population snapshots also reject incompatible weights. Keep errors and
  migration guidance accurate for both old and new models.
- Update the architecture-specific expectations in `tests/test_ga.py`,
  `tests/test_gameplay_trace.py`, and `tests/test_diagrams.py`, including
  crossover cut points, masks, and diagram node/edge counts. Verify batched
  and individual inference agree; do not remove behavior assertions merely
  to make tests pass. Add compatibility tests for the changed shapes.
- Regenerate both committed diagrams from the repository root and inspect
  them for clipping and correct labels, especially after changing layer count
  or width:

    ```console
    python -m scripts.generate_diagrams
    ```

    The generator writes `docs/images/neural-network.svg` and
    `docs/images/two-point-crossover.svg`. See the
    [animation pipeline](architecture/animation-pipeline.md) for trace
    capture and provenance; capture a new trace when illustrating a new model.
- Update current architecture descriptions, compatibility guidance, and the
  Unreleased changelog. Leave historical release descriptions intact.

The [browser demo](web-demo.md) is separate: its bundled model and exporter
still expect the legacy 7 → 10 → 8 → 2 contract. Changing Python layers does
not update browser inference or produce a compatible browser checkpoint.
Do not overwrite its model as part of a Python-only architecture change.

## 4. Verify and evaluate

With the project's development dependencies installed, run from the
repository root:

```console
ruff check .
pytest --cov=src --cov-report=term-missing
```

After updating documentation or public docstrings, install the docs
dependencies as described in
[development setup](development/development.md#preview-the-documentation-site-locally).
In PowerShell, replace the placeholders with distinct, new output directories.
The Zensical adapter requires a new or empty directory; MkDocs cleans its
output directory:

```powershell
python -m scripts.zensical_docs build --output-dir "<new-zensical-output>"
python -m mkdocs build --strict --site-dir "<new-mkdocs-output>"
```

Fix warnings instead of ignoring them.

Run a short fresh training smoke test, then play its compatible checkpoint.
For example, from the repository root:

```console
python -m src.train --population 20 --generations 1 --validation-games 2 --seed 334
```

Use the printed run directory to replace `<run-directory>` below; in
PowerShell, quote the path:

```powershell
python -m src.tester --checkpoint "<run-directory>\elite_model.pt"
```

A smoke test checks the workflow, not playing strength. Compare multiple
fresh runs with matched training settings and seeds, and use multiple
validation scenarios; retain the run settings, checkpoint provenance, and
results. The default two validation games are limited evidence. Dashboard
edge opacity is relative to the strongest signal in each frame, so brighter
or dimmer lines alone do not establish better play. See
[training tips](training.md) and [benchmark findings](benchmark-report.md).

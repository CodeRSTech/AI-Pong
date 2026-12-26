# Training tips

New to AI-Pong? Start with the [quickstart](quickstart.md) and
[first training run](first-training-run.md). Install the project dependencies
and run commands from the repository root. For a bounded headless run:

```bash
python -m src.train --population 20 --generations 1 --validation-games 2
```

The terminal reports the timestamped run directory under `runs/`. For a
rendered run use `python -m src.main`; `python -m src.tester` plays a saved
elite. Checkpoints cannot resume evolution, and the saved elite is the latest
generation's fitness winner, not necessarily the best-ever model.

!!! warning "Checkpoint compatibility"
    Current Python training produces three-output checkpoints. Older
    two-output and 7 → 10 → 5 → 3 Python checkpoints require matching code
    or retraining; the browser demo intentionally uses its separate legacy
    model. Checkpoints cannot resume an evolution run.

## Choose a task

- [Configure and run training](training/running.md): options, timing, rendered
  lifecycle, and examples.
- [Checkpoints, artifacts, and telemetry](training/artifacts.md): saved models,
  playback, movement, and exact record schemas.
- [Validation, serves, and benchmarking](training/evaluation.md): serve
  geometry, validation targets, and evaluating runs.

## Reference links

These links also preserve the original training-page section anchors.

- <a id="command-reference"></a>[Command reference](training/running.md#command-reference)
- <a id="generation-timeout"></a>[Generation timeout](training/running.md#generation-timeout)
- <a id="population-size"></a>[Population size](training/running.md#population-size)
- <a id="mutation-and-selection"></a>[Mutation and selection](training/running.md#mutation-and-selection)
- <a id="fitness-function"></a>[Fitness function](training/running.md#fitness-function)
- <a id="update-rate-speed-and-simulation-steps"></a>[Update rate, speed, and simulation steps](training/running.md#update-rate-speed-and-simulation-steps)
- <a id="rendered-generation-lifecycle"></a>[Rendered generation lifecycle](training/running.md#rendered-generation-lifecycle)
- <a id="saving-and-assessing-a-rendered-run"></a>[Saving and assessing a rendered run](training/running.md#saving-and-assessing-a-rendered-run)
- <a id="checkpoints"></a>[Checkpoints and playback](training/artifacts.md#checkpoints)
- <a id="comparing-ai-and-cpu-movement"></a>[Comparing AI and CPU movement](training/artifacts.md#comparing-ai-and-cpu-movement)
- <a id="serve-geometry-and-reachability"></a>[Serve geometry and reachability](training/evaluation.md#serve-geometry-and-reachability)
- <a id="validation-target"></a>[Validation target](training/evaluation.md#validation-target)
- <a id="headless-learning-benchmark"></a>[Headless learning benchmark](training/evaluation.md#headless-learning-benchmark)
- <a id="command-line-examples"></a>[Command-line examples](training/running.md#command-line-examples)

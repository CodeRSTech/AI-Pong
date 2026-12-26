# Run your first generation

Let's get a small population onto the court. You will install the project,
watch one generation train, and find its saved results. This is a smoke test:
one generation is enough to see the workflow, not to establish playing skill.

## Before you start

You need Python 3.10 or newer, Git, an internet connection to install
dependencies, and a desktop session capable of opening an Arcade window.
Commands below run from the project directory. The PyTorch dependency can take
time and disk space to install.

Clone the repository in a terminal:

```console
git clone https://github.com/CodeRSTech/AI-Pong.git
cd AI-Pong
python -m venv .venv
```

Activate the environment for your shell:

=== "Windows PowerShell"

    ```powershell
    .\.venv\Scripts\Activate.ps1
    ```

=== "macOS / Linux"

    ```bash
    source .venv/bin/activate
    ```

Then install the runtime dependencies:

```console
python -m pip install -r requirements.txt
```

!!! tip "Prefer a different PyTorch build?"
    See the [PyTorch installation selector](https://pytorch.org/get-started/locally/)
    for platform-specific options.

## Start the games

With the environment active, run:

```console
python -m src.main --population 20 --generations 1 --validation-games 2
```

An Arcade window opens on one representative game while the other players
are simulated alongside it. The player dashboard shows the displayed
network, statistics, and phase. Press **N** to hide or show it; add
`--no-sound` to the command if you prefer a silent window.

After gameplay, the top 10% play two fresh validation scenarios each; their
results contribute to selection before the winner is saved. When the finite run completes, the window stays open
with a completion status: close it to exit. Closing it earlier interrupts the
run, so validation results for the current generation may be incomplete.
Runtime depends on your machine; the generation timeout is simulated time,
and validation adds work after gameplay.

??? info "No graphical desktop?"
    Run the same small population without a window:

    ```console
    python -m src.train --population 20 --generations 1 --validation-games 2
    ```

    Progress appears in the terminal and the process exits when the run
    completes. Headless training is silent.

## Find what you made

The terminal prints a timestamped directory under `runs/`. Open that directory
to find `settings.json`, `metrics.csv`, `validation.csv`, and
`elite_model.pt`. The validation file is written only after the full suite
finishes; the model is saved after pooled validation and ranking.

To watch the latest saved elite in a new window, run:

```console
python -m src.tester
```

Close the viewer when you are done. If you have older runs, the newest
checkpoint may be incompatible; choose a current one with
`python -m src.tester --checkpoint "<path-to-elite-model>"`.
Only load checkpoints you trust.

!!! warning "A saved elite is not necessarily the best-ever player"
    `elite_model.pt` is overwritten with each generation's fitness winner
    after validation. Two validation games are quick feedback, not strong
    evidence of reliability. A checkpoint cannot resume an evolution run.

**Next:** [Follow your first training run](first-training-run.md) to understand
the loop and try a short headless experiment.

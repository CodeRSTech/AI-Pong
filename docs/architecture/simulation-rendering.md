# Arcade, simulation, and rendering

!!! info "Arcade"
    Arcade is a Python library for building and displaying 2D games. Here it
    provides the rendered window, event loop, and drawing API; it is not the
    neural-network or genetic-algorithm library.

## Game and PlayZone

`Game` owns one isolated `PlayZone` per individual. Active zones advance
together and their observations are batched for inference, while each network
independently selects its paddle's action. Only one zone is rendered.

`src/game.py` owns simulation scheduling and the shared window lifecycle.
`src/presentation.py` owns the Arcade window and dashboard; entity drawing
is in `src/components/drawing.py`. Simulation geometry remains y-down and is
converted only when drawing.

Each generation runs for its configured `TIME_OUT` budget.

???+ info "Note on `TIME_OUT`"
    `TIME_OUT` ends a generation after its normal-time budget, not after a
    fixed number of physical steps per player. Fast-forward can give zones
    different numbers of physical steps.

## Fast-forward

The version 1 fast-forward policy measures the angle from horizontal. At 30°
or steeper the multiplier is 1; it increases linearly to 5× at 0°. 

Time taken by a step is inversely proportional to its current multiplier from that
zone's fractional normal-time credit, with <= 5 steps per
tick. The angle is recalculated after every step, including collisions
and serves. 

Credit is reset at every epoch or validation scenario. 

The ball's
velocity and the network's observations are **not** multiplied. An almost
horizontal trajectory can still take a long time even at the 5× limit.

The rendered window draws one representative play zone and its neural
network visualization; the remaining population continues to be simulated
without individual rendering. Use `python -m src.main` for rendered training
or `python -m src.train` for headless training with progress logs. Both run
until interrupted unless `--generations` sets a limit.

In rendered training and `python -m src.tester`, press **N** to toggle the
player dashboard, which starts visible and contains the network, player
statistics, and progress through the current timed game. Hiding it narrows the window to the
existing court width and skips network drawing and the extra prediction used
to display activations; the population's batched gameplay inference continues.
The visibility choice persists while the training window changes phases.
Actual performance savings depend on the workload.

The gameplay representative is a display choice, not a promise that the
fitness-ranked elite is being shown. After gameplay ranking, the top 10% are
validated together; the winner after validation bonuses is checkpointed.

Rendering uses a high-contrast dark court with distinct player/CPU paddle
colors and a bright ball halo. Court markings, palette, and network-panel
styling are draw-only; they do not feed into observations or change simulation
state.

Paddle hits reflect the ball away from the contacted paddle, then steer the
reflected direction continuously according to horizontal impact position: a
center hit adds no angle and either edge adds up to 30° toward that side.
The angle is constrained to remain directed away from the paddle, and speed
is preserved. A ball moving toward an overlapping paddle is placed just
outside it after a hit, preventing repeated hits from one overlap. Wall and
score checks still precede paddle checks; in particular, crossing the scoring
boundary takes precedence over a simultaneous overlap. The
[browser demo](../web-demo.md#reading-a-rally) shares this collision order
but limits returns to 75° from the paddle normal and runs without fast-forward.
Runs recorded before this physics change are not directly
comparable to new runs without accounting for it.

Rendered games generate short paddle-hit, wall-bounce, and scoring tones with Pyglet's synthesis API, so no audio files or new dependencies are needed. Only the displayed zone plays audio, with per-event cooldowns to keep rapid rallies from becoming noisy. Sound is enabled by default in `src.main` and `src.tester`; pass `--no-sound` to either command to disable it. The headless trainer is silent, and audio events do not affect physics or fitness.

After each generation, the top 10% are evaluated together in fresh games with varied starting positions, directions, and durations. Both paddles use the configured training width. The headless evaluator and rendered suite share scenario setup and result aggregation. Every scenario uses the same fixed simulation delta in either mode, and Python, NumPy, and PyTorch RNG states are isolated and restored before selection and reproduction. Each candidate has an independent, identically seeded serve stream. Win and CPU-shutout rates influence the selection bonus and are recorded alongside each run's settings, metrics and checkpoints. Reaching the configured validation target sets a persistent green indicator in the rendered runner; training continues. `python -m src.tester` loads the newest run's elite for a one-player, unbounded viewing game and restores its saved simulation settings. Playback uses the same fixed delta as training; see [checkpoint playback](../training/artifacts.md#tester-playback) for settings and fallback behavior.

Training, validation, and tester playback share a difficulty-controlled serve
sampler. It selects a velocity and an ideal reflected landing together, so
initial position and velocity are correlated; scenario records include both.
This continuous model does not guarantee interception in the discrete game.
See [serve geometry](../training/evaluation.md#serve-geometry-and-reachability).

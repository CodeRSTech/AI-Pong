# Training performance

This page explains where headless and rendered training spends its time per
simulation tick, why throughput falls as the population grows, and how to
confirm the findings with a profiler.

!!! warning "Findings are from code analysis, not a profile"
    The ranking below comes from reading the tick loop in `src/game.py`,
    `src/components/playzone.py`, `src/ga/player.py` and
    `src/ga/network.py`. It has **not** yet been confirmed with a profiler.
    The only measurement is the observed symptom: about 440 ticks/s with a
    population of 250 on a machine whose GPU stayed lightly loaded, and a
    gradual slowdown as the population grew. Treat the table as a list of
    hypotheses to verify with [the profiling recipe](#profile-a-training-run).

## What a tick costs

The `ticks/s` value logged during headless training counts calls to
`Game.step`, not physical decisions. One tick gives every zone a time credit
and then runs up to five inner rounds
(`src/fast_forward.py`, `FAST_FORWARD_POLICY["maximum_multiplier"]`). In each
round, every zone with enough credit takes one *physical step*; shallow ball
trajectories are cheaper per step, so they take more steps per tick.

Each physical step is, in order:

1. `Player.look_into` fills one seven-value observation row per active zone.
2. `BatchedPopulationBrain.predict_batch` evaluates every active player in
   one batched forward pass and returns booleans on the host.
3. `Player.apply_move` and `PlayZone.update` move the paddle, CPU paddle and
   ball and resolve collisions, one zone at a time.

Steps 1 and 3 are plain Python executed one zone at a time. Step 2 is one
batched tensor operation per layer.

## Suspected bottlenecks

| # | Location | Cost | Scales with population | Confidence |
|---|---|---|---|---|
| 1 | Per-zone Python in `Game._physical_steps`: `look_into`, `apply_move`, `PlayZone.update` (`cpu_move`, `check_collisions`, `Ball.update_variables`) | Dozens of attribute reads, property calls (`Rectangle.left/right/top/bottom`) and float operations per zone per step, all under the GIL | Linearly | High |
| 2 | Writing the observation buffer and reading outputs: seven NumPy scalar stores per zone in `look_into`, and `bool(value)` on three NumPy values per zone in `_physical_steps` | NumPy scalar indexing is much slower than native floats and bools | Linearly | Medium |
| 3 | Scheduling in `Game.step`: `multiplier()` (`atan2` plus validation) is recomputed per zone for each of up to five rounds, and `active` lists are rebuilt each round | Python loop over every zone, up to 5 times per tick | Linearly | Medium |
| 4 | Fixed cost per `predict_batch` call: host-to-device copy, one `bmm`, bias add and activation launch per layer, then `.cpu().numpy()` | The matrices are tiny, so the call is dominated by kernel launch and synchronization latency, not arithmetic; the device sits mostly idle | Nearly constant until the population is very large | Medium |
| 5 | Subset steps in `predict_batch`: `index_select` copies each layer's weights and biases whenever only some zones are active | Extra allocations and launches on most rounds after the first | Linearly (copy size) | Medium |
| 6 | Per-event work: serves call `sample_serve` and `is_serve_reachable`; the sound callback closure is called per event even when headless | Occasional spikes per score | Linearly with scoring rate | Low |
| 7 | `Vec2` helpers use NumPy for scalar math (`np.hypot`, `np.cos`) where `math` is faster | Small, only where those helpers are used in a hot path | Linearly | Low |

### Why the GPU does not look busy

Items 1–3 run on a single CPU thread, so the device waits for Python between
steps. Item 4 means each forward pass is a few short kernels followed by a
blocking copy back to the host; utilization stays low even when the step
rate is limited by launches and synchronization. A faster GPU will not help
until the Python work and the per-step synchronization shrink.

### Why larger populations are somewhat slower

Items 1–3 and 5 grow linearly with the number of zones, while the brain's
fixed cost in item 4 barely changes. The per-step time is therefore
`fixed brain overhead + N × per-zone Python cost`, and the per-zone term
dominates as `N` grows. This is consistent with a gradual slowdown rather
than the sharp one expected if the brain were the limit.

!!! note "Outside the tick loop"
    Per-generation work (selection, crossover, rebuilding
    `BatchedPopulationBrain` with `torch.stack`, validation and telemetry)
    lowers end-to-end throughput but is not included in the logged
    `ticks/s`, so it does not explain the logged rate.

## Profile a training run

Prerequisites: the runtime and development dependencies from
[development](development.md), run from the repository root. Use a short
timeout and a fixed seed so runs are comparable; check
`python -m src.train --help` for the exact option names in your version.

```bash
python -m cProfile -o /tmp/train.prof -m src.train <your usual training options>
```

Replace the placeholder with the options you normally use (headless, a
population such as 250, and a short timeout), then inspect the result:

```bash
python -c "import pstats; pstats.Stats('/tmp/train.prof').sort_stats('cumulative').print_stats(30)"
```

To separate the brain from the simulation, wrap each section of
`Game._physical_steps` with `time.perf_counter()` in a scratch copy and
compare the totals; call `torch.cuda.synchronize()` before reading the clock
when using a GPU, otherwise device time is attributed to the next
synchronizing call. Repeat with 50, 250 and 500 players and record the
physical steps per tick (`sum(z.physical_steps for z in game.zones) /
game.normal_ticks`) beside `ticks/s`.

Expected outcome if the analysis is right: time in `look_into`,
`apply_move`, `PlayZone.update` and `Game.step` grows roughly linearly with
population, while `predict_batch` stays close to constant.

## Candidate improvements

These are **proposed and not implemented**. Each should be validated with the
profile above and must preserve RNG draw order and the observable simulation,
as described in the [simulation rules](../architecture/simulation-rendering.md).

| Direction | Addresses |
|---|---|
| Hold all zone state (ball, paddles, scores) in arrays and update every zone with vectorized operations | 1, 2, 3 |
| Fill observations from preallocated arrays and convert outputs with one vectorized `argmax`/boolean step instead of per-zone NumPy scalars | 2 |
| Cache each zone's fast-forward cost until its velocity changes | 3 |
| Keep activation inputs and outputs on the device across steps and synchronize once per tick, or mask inactive zones instead of `index_select` | 4, 5 |
| Use `math` instead of NumPy for scalar helpers | 7 |
| Shard zones across worker processes, each with its own brain, when vectorization is not enough | 1 |

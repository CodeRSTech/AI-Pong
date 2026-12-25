# AI-Pong documentation

AI-Pong evolves a small neural network population to play Pong. The Python simulation and genetic algorithm use PyTorch, while Arcade renders one representative play zone and its network.

## Get started

Install the project requirements and launch training from the repository root:

```bash
python -m pip install -r requirements.txt
python -m src.main
```

`python -m src.main` opens the rendered training runner. For headless runs with periodic progress reports, use `python -m src.train`. Both run continuously until interrupted unless `--generations` sets a limit. To view the most recently saved elite model, run `python -m src.tester`.

???+ info "Publishing this site"

    The deployment workflow publishes this documentation under `/AI-Pong/docs/`
    and the homepage under `/AI-Pong/` on pushes to `main` or manual dispatch
    from `main`. Before its first run, set **Settings → Pages → Build and
    deployment → Source** to **GitHub Actions**.

## Guides

- [Architecture](architecture/index.md): population evaluation, neural network, simulation, and rendering.
- [Changing the network architecture](network-customization.md): edit hidden layers, check compatibility, and evaluate changes.
- [Homepage model demo](web-demo.md): browser inference and exporting future checkpoints.
- [Fitness functions](fitness.md): the score-priority default and previous
  legacy formula.
- [Training tips](training.md): timeouts, population size, and mutation.
- [Compatibility and migration](releases/2.1.0.md): release and unreleased
  serve changes, fitness variants, and rendered timing.
- [Coordinate system](coordinates.md): simulation coordinates and Arcade rendering.
- [Roadmap](ROADMAP.md): current project direction.

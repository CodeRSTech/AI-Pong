# Roadmap

This roadmap summarizes the project's planned work. Priorities may change as the project evolves.

| Phase | Focus | Status | Related guide |
| --- | --- | --- | --- |
| 0 | Foundation: packaging, tests, and CI | Complete | [CI workflow](https://github.com/CodeRSTech/AI-Pong/blob/main/.github/workflows/ci.yml) |
| 1 | Documentation and repository hygiene | Complete | [Contributing](https://github.com/CodeRSTech/AI-Pong/blob/main/CONTRIBUTING.md) |
| 2 | Reproducible runs, correctness, and a training CLI | Complete | [Training tips](training.md) |
| 3 | Arcade visuals and effects | Complete | [Architecture](architecture/simulation-rendering.md) |
| 4 | Sound effects | Complete | [Architecture](architecture/simulation-rendering.md) |
| 5 | Lightweight browser demo | Available with a legacy two-output model; three-output support planned | [Web demo](web-demo.md) |
| 6 | Release process and distribution | Planned | [Changelog](https://github.com/CodeRSTech/AI-Pong/blob/main/CHANGELOG.md) |

The evolutionary design and current gameplay rules are described in the [architecture](architecture/index.md) and [fitness](fitness.md) guides. Proposed changes should be discussed in an issue before substantial work begins.

## Follow-up issue candidates

The following code-level TODOs were moved here for filing as focused GitHub issues:

- Revisit CPU paddle tracking so its response is more adaptive to the ball's distance and trajectory.
- Constrain respawn coordinates to a centered safe area that keeps the ball in play.

<a id="proposed-mutually-exclusive-actions-assessment-required"></a>

## Three-output follow-up (assessment required)

The Python network now has independent Left, Stay and Right outputs. Stay
overrides both directions; otherwise both or neither direction means no
movement. Python checkpoints require retraining for the current
**7 → 10 → 8 → 3** architecture. The browser remains on its legacy
two-output model until browser support and a suitable new checkpoint are ready.

| Surface | Required assessment if adopted |
|---|---|
| Network, GA and checkpoints | Retrain and evaluate a three-output population; old checkpoints are incompatible. |
| Gameplay, validation and tests | Compare the new policy without conflating physics changes. |
| Browser and export | Add three-output support to the exporter and browser, then explicitly select a compatible trained model. |
| Traces and animations | Recapture legacy traces and label historical clips; publish new footage only with appropriate provenance. |
| Homepage media | Replace historical footage when a suitable new recording exists. |

The three-output policy does not by itself imply improved play.

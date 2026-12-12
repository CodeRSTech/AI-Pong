# Roadmap

This roadmap summarizes the project's planned work. Priorities may change as the project evolves.

| Phase | Focus | Status | Related guide |
| --- | --- | --- | --- |
| 0 | Foundation: packaging, tests, and CI | Complete | [CI workflow](https://github.com/CodeRSTech/AI-Pong/blob/main/.github/workflows/ci.yml) |
| 1 | Documentation and repository hygiene | Complete | [Contributing](https://github.com/CodeRSTech/AI-Pong/blob/main/CONTRIBUTING.md) |
| 2 | Reproducible runs, correctness, and a training CLI | Complete | [Training tips](training.md) |
| 3 | Arcade visuals and effects | Complete | [Architecture](architecture/simulation-rendering.md) |
| 4 | Sound effects | Complete | [Architecture](architecture/simulation-rendering.md) |
| 5 | Lightweight browser demo | Planned | [README feature tracker](https://github.com/CodeRSTech/AI-Pong#feature-tracker) |
| 6 | Release process and distribution | Planned | [Changelog](https://github.com/CodeRSTech/AI-Pong/blob/main/CHANGELOG.md) |

The evolutionary design and current gameplay rules are described in the [architecture](architecture/index.md) and [fitness](fitness.md) guides. Proposed changes should be discussed in an issue before substantial work begins.

## Follow-up issue candidates

The following code-level TODOs were moved here for filing as focused GitHub issues:

- Revisit CPU paddle tracking so its response is more adaptive to the ball's distance and trajectory.
- Constrain respawn coordinates to a centered safe area that keeps the ball in play.

## Proposed mutually exclusive actions (assessment required)

The current network has two independent Left and Right outputs; both or
neither mean no movement. A possible future design uses three mutually
exclusive Left/Stay/Right outputs, changing **7 → 10 → 8 → 2** to
**7 → 10 → 8 → 3**. This is a proposal, not an implemented change. Before
choosing a decoding rule or implementing it, assess the tradeoffs and get
approval. In particular:

| Surface | Required assessment if adopted |
|---|---|
| Network, GA and checkpoints | Change output shape and batched inference; decide how to retrain or migrate old checkpoints without silently misinterpreting weights. |
| Gameplay, validation and tests | Define exclusive decoding and tie behavior, update labels and tests, and compare behavior without conflating physics changes. |
| Browser and export | Update exporter validation, JSON schema/compatibility, JavaScript inference and parity tests; explicitly select a compatible model. |
| Traces and animations | Review gameplay trace schema, validation, decision scenes and existing recorded clips; regenerate or clearly label incompatible examples. |
| Diagrams and documentation | Regenerate `docs/images/neural-network.svg` and relevant crossover diagrams; update [neural network](architecture/neural-network.md), all architecture references and labels. |
| Homepage media | Review `assets/demo.gif`, homepage text and other embedded visuals; replace with suitable new footage or label historical media accurately. |

This assessment does not imply a three-output policy will improve play.

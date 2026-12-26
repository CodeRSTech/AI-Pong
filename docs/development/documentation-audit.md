# Documentation audit

This audit records the initial documentation review and a backlog for later
improvements. It is an editorial assessment, not a proof that every
technical claim or external link is correct. The first round reorganized
navigation and the newcomer journey; the next round split the training
reference and rewrote the architecture overview. Remaining recommendations
are future work.

## What we found

The site has valuable technical detail, source-driven diagrams, examples,
and unusually explicit limitations. The main obstacle is finding the right
level of detail at the right moment: the old home and overview repeated one
another, while the training page mixed a short introduction with a large
reference on telemetry, timing, validation, and benchmarking.

The new path separates a [quickstart](../quickstart.md) from a
[first-run walkthrough](../first-training-run.md) and leaves the detailed
[training guide](../training.md) as a map to focused references. Existing
training and release landing URLs remain in place. The generated API reference has its own
top-level navigation entry because the current generation hook requires it.

## Page-by-page review

Priority is a suggested order for future editorial work, not a commitment to
change technical behavior.

| Page | Audience and assessment | Disposition |
|---|---|---|
| [Home](../index.md) | New readers need a reason to care and a clear first step; the former page mixed setup with site-publishing instructions. | Rewritten in this round. |
| [Documentation map](../docs-overview.md) | Useful for returning readers, but previously duplicated the home page. | Refocused as a task-based map. |
| [Quickstart](../quickstart.md) | Newcomers need setup, a bounded run, and a visible result. | Added in this round. |
| [First training run](../first-training-run.md) | Newcomers need a story connecting a run to its saved results and limitations. | Added in this round. |
| [Training](../training.md) | Operators need both task guidance and detailed options and artifact schemas. | Split into focused guides; keep optional context collapsible and essential guidance visible. |
| [Network customization](../network-customization.md) | Contributors get a practical, careful compatibility checklist. | Medium: improve orientation and examples after the beginner path. |
| [Benchmark findings](../benchmark-report.md) | Researchers get evidence and important caveats, but multiple experiments make the narrative dense. | High: add an experiment map and clearer historical/current labels; preserve evidence. |
| [Web demo](../web-demo.md) | Readers get a clear compatibility warning, but usage and exporter internals compete for attention. | Medium: lead with watching, then separate maintainer export details. |
| [Architecture overview](../architecture/index.md) | Readers need to connect an individual decision with population-wide evolution. | Rewritten as a visual tour; implementation and migration details remain available. |
| [Genetic algorithm](../architecture/genetic-algorithm.md) | Curious readers get a precise crossover diagram and mechanics; the opening assumes GA familiarity. | High: add an intuitive worked example before the detailed rules. |
| [Neural network](../architecture/neural-network.md) | Developers get current shapes and a generated diagram; model mechanics and planned animation details share the page. | Medium: explain one decision before the technical and tooling sections. |
| [Simulation and rendering](../architecture/simulation-rendering.md) | Contributors get essential physics and timing detail, but several responsibilities share long paragraphs. | Medium: organize by question and add a compact flow illustration. |
| [Animation pipeline](../architecture/animation-pipeline.md) | Maintainers get reproducible capture guidance and clear planned-work labels. | Low: separate available steps from the future production checklist more visibly. |
| [Fitness](../fitness.md) | Experimenters need both an intuitive explanation and precise formulas. | Added a worked example and kept formulas in optional details. |
| [Coordinates](../coordinates.md) | Contributors get a concise, accurate-looking coordinate convention. | Medium: add a small y-down/y-up diagram and worked conversion. |
| [Development](development.md) | Contributors get practical setup and verification commands. | Medium: distinguish contributor setup from user setup and link the quickstart. |
| [Documentation style](documentation-style.md) | Authors get useful conventions, stable-anchor guidance, and Material examples. | Keep current; evolve with the tutorial and audit findings. |
| [Defensive guards](defensive-guards.md) | Contributors get concrete examples of boundary validation. | Low: retain as a focused implementation guide. |
| [Roadmap](../ROADMAP.md) | Contributors can distinguish planned browser work, but completed phases and follow-up ideas compete. | Medium: review priorities and separate active from historical work. |
| [Release 2.1.0](../releases/2.1.0.md) | Upgraders get migration context, including a historical CPU-calibrated fitness description. | Annotated the later version-3 change; preserve release history. |
| [Release 2.0.0](../releases/2.0.0.md) | Upgraders get useful compatibility boundaries and later-change notes. | Preserve historical content and URL; annotate later changes only when needed. |
| [Release 1.4.0](../releases/1.4.0.md) | Maintainers get detailed historical artifacts and migration context. | Preserve historical content and URL; direct current users to current guides. |
| This audit | Documentation maintainers get a point-in-time backlog. | Revisit after deciding the next rewrite. |

## Generated pages and supporting files

- The API reference is generated from `src/` docstrings by
  `scripts/docs_reference.py`; improve source docstrings rather than editing
  generated pages. Its navigation is separate from the authored guides.
- The network and crossover SVGs are generated from source; keep their
  regeneration workflow and semantic color descriptions intact.
- Benchmark CSV, JSON, JSONL, and SVG files support specific historical claims;
  preserve their provenance rather than treating them as prose to rewrite.
- The logo assets, MathJax script, and reference stylesheet support the site
  rather than forming standalone reading material. Assess visual changes
  alongside accessibility and the generated reference.

## Suggested next decision

With training, architecture and fitness more approachable, choose between a
worked genetic-algorithm example and a clearer benchmark experiment map based
on reader feedback.

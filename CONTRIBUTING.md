# Contributing

Thanks for helping improve AI-Pong. Bug reports, documentation improvements, and focused code changes are welcome.

## Development setup

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the project and development tools:

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
```

PyTorch may be installed separately with a CPU-only wheel if you do not need CUDA; see the [PyTorch install selector](https://pytorch.org/get-started/locally/).

## Before opening a pull request

- Run `ruff check .` and `pytest`.
- Keep changes focused and include or update tests when behavior changes.
- Update relevant documentation, including configuration and user-facing behavior.
- Add an `Unreleased` changelog entry for notable changes, or explain why an
  entry is unnecessary. See [changelog and releases](#changelog-and-releases).
- Describe the problem, the approach, and any manual verification in the pull-request description.

Use the repository's issue templates for bug reports and feature requests. Please do not include private checkpoints or other large generated model files unless they are necessary to explain the change.

## Changelog and releases

Update `CHANGELOG.md` under `Unreleased` alongside notable features,
user-facing behavior/CLI/default changes, fixes, compatibility breaks, and
removals. Describe the impact concisely; a guide update alone does not replace
the entry. Replace "No unreleased changes." when adding the first entry.
Routine non-notable work, such as typo-only edits or tests without behavior
changes, can omit an entry with an explanation in the PR.

Ordinary changes do **not** require a version bump. For an explicitly requested
release update, select the version based on compatibility impact, promote
Unreleased notes, and synchronize package metadata in `pyproject.toml`, the
changelog, `docs/releases/<version>.md`, MkDocs navigation, and current-release
links in the README, homepage, and docs landing pages. Explain migration
requirements, distinguish Python and browser compatibility, and preserve
historical release URLs and accurately labeled historical behavior.

The PR checklist supports review but is not an automated changelog gate.
Tagging or publishing a release is a separate maintainer decision.

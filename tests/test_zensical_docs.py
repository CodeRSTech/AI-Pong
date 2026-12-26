"""Tests for staging the existing API reference for Zensical."""

from pathlib import Path

import pytest

pytest.importorskip("mkdocs")
pytest.importorskip("yaml")

from scripts.zensical_docs import build, input_files, sync_project


@pytest.fixture
def documentation_project(tmp_path: Path) -> Path:
    """Create a small source tree without importing its Python modules."""
    root = tmp_path / "project"
    (root / "docs").mkdir(parents=True)
    (root / "overrides").mkdir()
    (root / "src").mkdir()
    (root / "docs" / "index.md").write_text("# Home\n", encoding="utf-8")
    (root / "src" / "__init__.py").write_text('"""Example package."""\n', encoding="utf-8")
    (root / "src" / "example.py").write_text('"""Example module."""\n\ndef value():\n    return 1\n', encoding="utf-8")
    (root / "mkdocs.yml").write_text(
        "site_name: Test\n"
        "repo_url: https://example.com/example/project\n"
        "theme:\n  name: material\n"
        "hooks:\n  - scripts/docs_reference.py\n\n"
        "plugins:\n  - search\n  - mkdocstrings:\n"
        "      handlers:\n        python:\n          paths: [.]\n"
        "          load_external_modules: false\n"
        "          options:\n            allow_inspection: false\n"
        "nav:\n  - Home: index.md\n  - API Reference: reference/api/index.md\n",
        encoding="utf-8",
    )
    return root


def test_staging_preserves_reference_pages_and_updates_sources(documentation_project: Path, tmp_path: Path):
    """Changed and deleted modules update the staged reference and navigation."""
    root = documentation_project
    stage = tmp_path / "stage"
    previous = sync_project(root, stage, {})
    page = stage / "docs" / "reference" / "api" / "src" / "example" / "index.md"
    assert "::: src.example" in page.read_text(encoding="utf-8")
    assert "View source code" in page.read_text(encoding="utf-8")
    assert "https://example.com/example/project/blob/main/src/example.py" in page.read_text(encoding="utf-8")
    assert "reference/api/src/example/index.md" in (stage / "zensical.yml").read_text(encoding="utf-8")

    (root / "src" / "example.py").unlink()
    (root / "src" / "next.py").write_text('"""New module."""\n', encoding="utf-8")
    assert input_files(root) != previous
    sync_project(root, stage, previous)
    assert not page.exists()
    assert not (stage / "src" / "example.py").exists()
    assert (stage / "docs" / "reference" / "api" / "src" / "next" / "index.md").is_file()


def test_staging_resolves_api_assets_and_rejects_missing_assets(documentation_project: Path, tmp_path: Path):
    """API images are resolved relative to their generated module page."""
    root = documentation_project
    assets = root / "docs" / "assets" / "api"
    assets.mkdir(parents=True)
    (assets / "example.svg").write_text("<svg></svg>", encoding="utf-8")
    (root / "src" / "example.py").write_text(
        '"""<img src="api-asset:example.svg">"""\n', encoding="utf-8"
    )
    stage = tmp_path / "stage"
    previous = sync_project(root, stage, {})
    staged = (stage / "src" / "example.py").read_text(encoding="utf-8")
    assert 'src="../../../../assets/api/example.svg"' in staged

    (assets / "example.svg").unlink()
    with pytest.raises(ValueError, match="API asset does not exist"):
        sync_project(root, stage, previous)


def test_build_rejects_nonempty_output(documentation_project: Path, tmp_path: Path):
    """A build cannot overwrite a user's existing output files."""
    output = tmp_path / "output"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="new or empty"):
        build(documentation_project, output)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_build_publishes_the_existing_reference_routes(documentation_project: Path, tmp_path: Path):
    """A strict Zensical build includes the generated landing and module pages."""
    pytest.importorskip("zensical")
    root = documentation_project
    (root / "src" / "__init__.py").write_text(
        '"""Example package."""\nfrom .example import value\n__all__ = ["value"]\n', encoding="utf-8"
    )
    assets = root / "docs" / "assets" / "api"
    assets.mkdir(parents=True)
    (assets / "example.svg").write_text("<svg></svg>", encoding="utf-8")
    (root / "src" / "example.py").write_text(
        '"""Example module. <img src="api-asset:example.svg">"""\n'
        "def value():\n    return 1\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    build(root, output)
    landing = output / "reference" / "api" / "index.html"
    page = output / "reference" / "api" / "src" / "example" / "index.html"
    assert landing.is_file()
    text = page.read_text(encoding="utf-8")
    assert "Example module." in text
    assert 'id="src.example.value"' in text
    assert "https://example.com/example/project/blob/main/src/example.py" in text
    assert 'src="../../../../assets/api/example.svg"' in text
    package_page = (output / "reference" / "api" / "src" / "index.html").read_text(encoding="utf-8")
    assert "Public re-exports" in package_page

"""Build or serve Zensical documentation with the existing API reference.

Zensical cannot run the MkDocs hook that creates the reference. This adapter
generates the same pages in a temporary project, leaving the source tree
untouched. The MkDocs build remains available independently.
"""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

from scripts import docs_reference


ROOT = Path(__file__).resolve().parents[1]
API_PREFIX = Path(*docs_reference.API_ROOT.parts)
POLL_SECONDS = 0.5


def input_files(root: Path) -> dict[Path, tuple[int, int]]:
    """Return a change-detection snapshot of documentation and Python sources."""
    files = [root / "mkdocs.yml"]
    for folder in ("docs", "overrides", "src"):
        directory = root / folder
        if not directory.is_dir():
            raise ValueError(f"Required documentation input is missing: {directory}")
        files.extend(
            path for path in directory.rglob("*")
            if path.is_file() and (folder != "src" or path.suffix == ".py")
        )
    if not files[0].is_file():
        raise ValueError(f"Required documentation configuration is missing: {files[0]}")
    return {path.relative_to(root): (path.stat().st_mtime_ns, path.stat().st_size) for path in files}


def write_changed(path: Path, text: str) -> None:
    """Write generated text only when it differs, avoiding needless rebuilds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def resolve_source_assets(text: str, module: docs_reference.Module, root: Path) -> str:
    """Resolve and validate API image references in a staged source module."""
    asset_root = (root / "docs" / Path(*docs_reference.API_ASSET_ROOT.parts)).resolve()

    def replace(match):
        raw_path = match.group("path")
        asset = PurePosixPath(raw_path)
        if "\\" in raw_path or asset.is_absolute() or not asset.parts or ".." in asset.parts:
            raise ValueError(f"Invalid API asset reference: {raw_path}")
        target = docs_reference.API_ASSET_ROOT / asset
        asset_path = (root / "docs" / Path(*target.parts)).resolve()
        if not asset_path.is_relative_to(asset_root) or not asset_path.is_file():
            raise ValueError(f"API asset does not exist: {target}")
        return f"{match.group('prefix')}{docs_reference.relative_link(module.page, target)}{match.group('quote')}"

    return docs_reference.API_ASSET_REFERENCE.sub(replace, text)


def sync_project(root: Path, stage: Path, previous: dict[Path, tuple[int, int]]) -> dict[Path, tuple[int, int]]:
    """Synchronize inputs and regenerate the existing API pages in a temporary project."""
    if (root / "docs" / API_PREFIX).exists():
        raise ValueError(f"docs/{docs_reference.API_ROOT} is reserved for generated API pages")
    current = input_files(root)
    modules = docs_reference.discover_modules(root)
    by_source = {module.source.relative_to(root): module for module in modules}
    config = (root / "mkdocs.yml").read_text(encoding="utf-8")
    repo_lines = [line for line in config.splitlines() if line.startswith("repo_url:")]
    if len(repo_lines) != 1:
        raise ValueError("mkdocs.yml must define one repo_url")
    repo_url = yaml.safe_load(repo_lines[0])["repo_url"]
    if not isinstance(repo_url, str) or not repo_url:
        raise ValueError("mkdocs.yml repo_url must be a nonempty string")

    for relative, signature in current.items():
        if relative == Path("mkdocs.yml") or (relative not in by_source and previous.get(relative) == signature):
            continue
        source, target = root / relative, stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative in by_source:
            text = resolve_source_assets(source.read_text(encoding="utf-8"), by_source[relative], root)
            write_changed(target, text)
        else:
            shutil.copy2(source, target)
    for relative in previous.keys() - current.keys():
        if relative != Path("mkdocs.yml"):
            (stage / relative).unlink()

    generated: set[Path] = set()
    for module in modules:
        target = stage / "docs" / Path(*module.page.parts)
        write_changed(target, docs_reference.module_page(module, modules, root, repo_url.rstrip("/")))
        generated.add(target)
    package = next((module for module in modules if module.name == "src"), None)
    if package is None:
        raise ValueError(f"API source package is missing: {root / 'src' / '__init__.py'}")
    landing = "# API reference\n\nGenerated from source; edit Python docstrings, not these pages.\n\n"
    landing += "[src package index](src/index.md)\n\n"
    for child in docs_reference.children(package, modules):
        landing += f"- [{child.name.rsplit('.', 1)[-1]}]({docs_reference.relative_link(docs_reference.API_ROOT / 'index.md', child.page)})\n"
    landing_path = stage / "docs" / API_PREFIX / "index.md"
    write_changed(landing_path, landing)
    generated.add(landing_path)
    for old in (stage / "docs" / API_PREFIX).rglob("*.md"):
        if old not in generated:
            old.unlink()

    theme_marker = "  name: material\n"
    nav_marker = "  - API Reference: reference/api/index.md"
    hook_marker = "hooks:\n  - scripts/docs_reference.py\n\n"
    if theme_marker not in config or nav_marker not in config or hook_marker not in config:
        raise ValueError("mkdocs.yml is missing the expected theme, API hook, or navigation entry")
    config = config.replace(hook_marker, "", 1)
    config = config.replace(theme_marker, theme_marker + "  variant: modern\n", 1)
    nav = [{"API Reference": ["reference/api/index.md", *docs_reference.api_navigation(modules)]}]
    nav_yaml = yaml.safe_dump(nav, sort_keys=False, allow_unicode=True).rstrip()
    config = config.replace(nav_marker, "\n".join(f"  {line}" for line in nav_yaml.splitlines()), 1)
    if "\nwatch:\n" in config:
        raise ValueError("mkdocs.yml already defines watch; update the Zensical adapter to merge its paths")
    write_changed(stage / "zensical.yml", "site_dir: site\nwatch:\n  - src\n" + config)
    return current


def build(root: Path, output: Path) -> None:
    """Build a strict Zensical site into a new or empty output directory."""
    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Documentation output must be a new or empty directory: {output}")
    with tempfile.TemporaryDirectory(prefix="ai-pong-docs-") as directory:
        stage = Path(directory)
        sync_project(root, stage, {})
        subprocess.run([sys.executable, "-m", "zensical", "build", "--strict", "-f", "zensical.yml"],
                       cwd=stage, check=True)
        shutil.copytree(stage / "site", output, dirs_exist_ok=True)


def serve(root: Path, address: str) -> None:
    """Serve a live preview and synchronize documentation and source changes."""
    with tempfile.TemporaryDirectory(prefix="ai-pong-docs-") as directory:
        stage = Path(directory)
        previous = sync_project(root, stage, {})
        process = subprocess.Popen(
            [sys.executable, "-m", "zensical", "serve", "-f", "zensical.yml", "-a", address],
            cwd=stage,
        )
        interrupted = False
        try:
            while process.poll() is None:
                time.sleep(POLL_SECONDS)
                if input_files(root) != previous:
                    previous = sync_project(root, stage, previous)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            if process.poll() is None:
                process.terminate()
            returncode = process.wait()
        if returncode and not interrupted:
            raise RuntimeError(f"Zensical preview exited with status {returncode}")


def main() -> None:
    """Run the documentation build or preview command."""
    if sys.version_info < (3, 11):
        raise RuntimeError("Zensical requires Python 3.11 or newer; use MkDocs for Python 3.10.")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build", help="Build into a new or empty output directory")
    build_parser.add_argument("--output-dir", type=Path, required=True)
    serve_parser = commands.add_parser("serve", help="Serve a live documentation preview")
    serve_parser.add_argument("--address", default="127.0.0.1:8000")
    args = parser.parse_args()
    if args.command == "build":
        build(ROOT, args.output_dir)
    else:
        serve(ROOT, args.address)


if __name__ == "__main__":
    main()

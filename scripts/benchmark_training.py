"""Evaluate saved generation elites on a fixed, reproducible scenario suite."""

import argparse
import csv
import hashlib
import html
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import torch

from src.ga.validation import EliteValidator
from src.tester import load_player


FIELDS = (
    "generation", "games", "wins", "losses", "ties", "win_rate", "shutouts",
    "shutout_rate", "player_score", "cpu_score", "mean_score_difference",
    "checkpoint_sha256",
)


def _generations(path: Path) -> list[int]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "generation" not in reader.fieldnames:
            raise ValueError(f"{path} is missing the generation column.")
        return [int(row["generation"]) for row in reader]


def validate_run(run_dir: Path) -> tuple[dict, list[Path]]:
    """Reject incomplete runs rather than plotting a misleading partial curve."""
    settings_path = run_dir / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    count = settings.get("generations")
    if settings.get("render") is not False or type(count) is not int or count < 1:
        raise ValueError("Benchmark requires a finite headless training run.")
    expected = list(range(count))
    for name in ("metrics.csv", "validation.csv"):
        if _generations(run_dir / name) != expected:
            raise ValueError(f"{name} must contain exactly the completed generations {expected}.")
    checkpoints = [run_dir / "checkpoints" / f"p0gen{generation}.pt" for generation in expected]
    missing = [str(path) for path in checkpoints if not path.is_file()]
    if missing:
        raise ValueError(f"Missing generation checkpoints: {', '.join(missing)}")
    return settings, checkpoints


def _plot(rows: list[dict], field: str, label: str, games: int, output: Path) -> None:
    """Write a dependency-free SVG line chart including data points."""
    width, height = 900, 420
    left, right, top, bottom = 105, 870, 70, 350
    values = [row[field] for row in rows]
    low, high = (0.0, 1.0) if field == "win_rate" else (min(0.0, min(values)), max(0.0, max(values)))
    if low == high:
        low -= 1
        high += 1
    x_span = max(1, len(rows) - 1)
    points = [
        (left + (right - left) * index / x_span, bottom - (bottom - top) * (value - low) / (high - low))
        for index, value in enumerate(values)
    ]
    polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    circles = "\n".join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#087f8c"/>' for x, y in points)
    escaped = html.escape(label)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">
<title id="title">{escaped} by generation</title>
<desc id="description">Generation elite evaluated on the same {games} scenarios per generation.</desc>
<rect width="100%" height="100%" fill="white"/>
<g font-family="sans-serif" fill="#222">
<text x="{width / 2}" y="28" text-anchor="middle" font-size="20">{escaped} by generation</text>
<text x="{width / 2}" y="50" text-anchor="middle" font-size="13">Fixed suite: {games} games per generation</text>
<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#333"/>
<text x="{left - 10}" y="{top + 5}" text-anchor="end">{high:.2f}</text>
<text x="{left - 10}" y="{bottom + 5}" text-anchor="end">{low:.2f}</text>
<text x="{left}" y="{bottom + 24}" text-anchor="middle">{rows[0]["generation"]}</text>
<text x="{right if len(rows) > 1 else left}" y="{bottom + 42}" text-anchor="middle">{rows[-1]["generation"] if len(rows) > 1 else ""}</text>
<text x="{width / 2}" y="412" text-anchor="middle">Generation</text>
<text transform="translate(22 {(top + bottom) / 2}) rotate(-90)" text-anchor="middle">{escaped}</text>
<polyline points="{polyline}" fill="none" stroke="#087f8c" stroke-width="2"/>
{circles}
</g></svg>
'''
    output.write_text(svg, encoding="utf-8")


def benchmark(run_dir: Path, output_dir: Path, *, seed: int, games: int) -> None:
    """Benchmark all elites and preserve the inputs and outcomes for auditing."""
    if games < 1:
        raise ValueError("Benchmark games must be at least 1.")
    settings, checkpoints = validate_run(run_dir)
    if settings.get("seed") is None or seed % (2**32) == settings["seed"] % (2**32):
        raise ValueError("Benchmark seed must differ from the training seed modulo 2**32.")
    torch.set_num_threads(settings["torch_threads"])
    validator = EliteValidator(
        seed=seed, games=games, fps=settings["fps"], speed=settings["speed"],
        steps_per_frame=settings["steps_per_frame"],
        width=settings["variables"]["WIDTH"], height=settings["variables"]["HEIGHT"],
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    git_root = Path(__file__).resolve().parents[1]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=git_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=git_root,
        check=True, capture_output=True, text=True,
    ).stdout
    packages = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True
    ).stdout
    (output_dir / "requirements-freeze.txt").write_text(packages, encoding="utf-8")
    provenance = {
        "evaluation_commit": revision,
        "evaluation_tracked_worktree_dirty": bool(dirty),
        "training_settings": settings,
        "benchmark_seed": seed,
        "benchmark_games": games,
        "scenario_generation": 0,
        "duration_range_seconds": validator.duration_range,
        "paddle_width_range_pixels": validator.paddle_width_range,
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch_device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_threads": torch.get_num_threads(),
        "benchmark_argv": [
            sys.executable, "-m", "scripts.benchmark_training", "--run-dir", str(run_dir),
            "--output-dir", str(output_dir), "--seed", str(seed), "--games", str(games),
        ],
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    rows = []
    with (output_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as csv_file, \
            (output_dir / "scenarios.jsonl").open("w", encoding="utf-8") as scenario_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        writer.writeheader()
        for generation, checkpoint in enumerate(checkpoints):
            player = load_player(checkpoint)
            result = validator.evaluate(player, 0)
            scenarios = result["scenarios"]
            player_score = sum(scenario["player_score"] for scenario in scenarios)
            cpu_score = sum(scenario["cpu_score"] for scenario in scenarios)
            checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            row = {
                "generation": generation, **{key: result[key] for key in (
                    "games", "wins", "losses", "ties", "win_rate", "shutouts", "shutout_rate"
                )},
                "player_score": player_score, "cpu_score": cpu_score,
                "mean_score_difference": (player_score - cpu_score) / games,
                "checkpoint_sha256": checkpoint_hash,
            }
            if not all(math.isfinite(row[key]) for key in ("win_rate", "shutout_rate", "mean_score_difference")):
                raise ValueError(f"Non-finite benchmark result for generation {generation}.")
            writer.writerow(row)
            scenario_file.write(json.dumps({
                "generation": generation, "checkpoint_sha256": checkpoint_hash, "scenarios": scenarios,
            }) + "\n")
            csv_file.flush()
            scenario_file.flush()
            rows.append(row)
    _plot(rows, "win_rate", "Win rate", games, output_dir / "win-rate.svg")
    _plot(rows, "mean_score_difference", "Mean AI minus CPU score", games, output_dir / "score-difference.svg")
    (output_dir / "complete.json").write_text(json.dumps({
        "generations": len(rows),
        "games_per_generation": games,
        "total_games": len(rows) * games,
    }, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="completed headless training run directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for benchmark results")
    parser.add_argument("--seed", type=int, required=True, help="evaluation seed, distinct from training seed")
    parser.add_argument("--games", type=int, default=20, help="fixed scenarios per generation (default: 20)")
    args = parser.parse_args(argv)
    benchmark(args.run_dir, args.output_dir, seed=args.seed, games=args.games)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

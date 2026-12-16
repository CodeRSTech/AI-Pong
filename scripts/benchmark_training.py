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
import warnings
from dataclasses import asdict
from pathlib import Path

import torch

from src.fast_forward import FAST_FORWARD_POLICY
from src.components.serves import spawn_bounds
from src.ga.validation import EliteValidator
from src.tester import load_player
from src.variables import VARIABLES, validate_paddle_width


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


def validate_run(run_dir: Path, *, rendered_prefix: bool = False) -> tuple[dict, list[Path]]:
    """Reject incomplete runs rather than plotting a misleading partial curve."""
    settings_path = run_dir / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    count = settings.get("generations")
    if rendered_prefix:
        if settings.get("render") is not True or (count is not None and (type(count) is not int or count < 1)):
            raise ValueError("Rendered-prefix mode requires a rendered run with a valid generation limit.")
        metrics = _generations(run_dir / "metrics.csv")
        validation = _generations(run_dir / "validation.csv")
        if not validation:
            raise ValueError("Rendered run has no fully validated generations.")
        expected = list(range(len(validation)))
        if validation != expected or metrics not in (expected, expected + [len(expected)]):
            raise ValueError("Rendered metrics and validation must form a contiguous completed prefix.")
        if count is not None and (len(metrics) > count or len(validation) > count):
            raise ValueError("Rendered run exceeds its configured generation limit.")
        scenario_file = run_dir / "validation_scenarios.jsonl"
        with scenario_file.open(encoding="utf-8") as file:
            scenarios = [json.loads(line) for line in file]
        games = settings["validation"]["games"]
        if len(scenarios) != len(expected) or any(
            not isinstance(item, dict) or item.get("generation") != generation
            or not isinstance(item.get("scenarios"), list) or len(item["scenarios"]) != games
            for generation, item in zip(expected, scenarios)
        ):
            raise ValueError("Validation scenarios must cover every completed generation and game.")
        with (run_dir / "validation.csv").open(newline="", encoding="utf-8") as file:
            for row, item in zip(csv.DictReader(file), scenarios):
                matches = item["scenarios"]
                if (
                    int(row["games"]) != games
                    or int(row["wins"]) != sum(s["player_score"] > s["cpu_score"] for s in matches)
                    or int(row["losses"]) != sum(s["player_score"] < s["cpu_score"] for s in matches)
                    or int(row["ties"]) != sum(s["player_score"] == s["cpu_score"] for s in matches)
                    or int(row["shutouts"]) != sum(s["cpu_score"] == 0 for s in matches)
                ):
                    raise ValueError("Validation summary does not match scenario outcomes.")
    else:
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


def benchmark(run_dir: Path, output_dir: Path, *, seed: int, games: int, rendered_prefix: bool = False) -> None:
    """Benchmark all elites and preserve the inputs and outcomes for auditing."""
    if games < 1:
        raise ValueError("Benchmark games must be at least 1.")
    settings, checkpoints = validate_run(run_dir, rendered_prefix=rendered_prefix)
    if settings.get("fast_forward") != FAST_FORWARD_POLICY:
        warnings.warn(
            "Training and evaluation fast-forward policies differ; results are not directly comparable.",
            UserWarning,
            stacklevel=2,
        )
    source_files = [run_dir / name for name in (
        "settings.json", "metrics.csv", "validation.csv", "validation_scenarios.jsonl",
    )] + checkpoints
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    if settings.get("seed") is None or seed % (2**32) == settings["seed"] % (2**32):
        raise ValueError("Benchmark seed must differ from the training seed modulo 2**32.")
    torch.set_num_threads(settings["torch_threads"])
    paddle_width = settings["variables"].get("PADDLE_WIDTH", 80)
    validate_paddle_width(paddle_width, settings["variables"]["WIDTH"])
    spawn_settings = settings.get("spawn", {})
    if "difficulty" in spawn_settings:
        difficulty = spawn_settings["difficulty"]
    else:
        difficulty = VARIABLES["DIFFICULTY"]
        warnings.warn(
            "Training and evaluation serve policies differ; legacy runs use the current default difficulty.",
            UserWarning,
            stacklevel=2,
        )
    validator = EliteValidator(
        seed=seed, games=games, fps=settings["fps"], speed=settings["speed"],
        steps_per_frame=settings["steps_per_frame"],
        width=settings["variables"]["WIDTH"], height=settings["variables"]["HEIGHT"],
        paddle_width=paddle_width,
        difficulty=difficulty,
    )
    effective = spawn_bounds(validator.serve_geometry, 1).effective_serve_forgiveness
    if effective < 1.0 - difficulty / 10.0 - 1e-12:
        warnings.warn(
            f"Evaluation serve forgiveness is clamped to {effective:.2%} by the court geometry.",
            UserWarning,
            stacklevel=2,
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
        "evaluation_serve_policy": {
            "difficulty": difficulty,
            "serve_forgiveness": 1.0 - difficulty / 10.0,
            "up": asdict(spawn_bounds(validator.serve_geometry, -1)),
            "down": asdict(spawn_bounds(validator.serve_geometry, 1)),
        },
        "evaluation_fast_forward": FAST_FORWARD_POLICY,
        "source_mode": "rendered" if rendered_prefix else "headless",
        "configured_generations": settings["generations"],
        "validated_generations": len(checkpoints),
        "excluded_unvalidated_generations": len(_generations(run_dir / "metrics.csv")) - len(checkpoints),
        "source_completion": (
            "unverified; stopped run confirmed by operator" if rendered_prefix else "completed"
        ),
        "benchmark_seed": seed,
        "benchmark_games": games,
        "scenario_generation": 0,
        "duration_range_seconds": validator.duration_range,
        "paddle_width_range_pixels": [validator.paddle_width, validator.paddle_width],
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch_device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_threads": torch.get_num_threads(),
        "benchmark_argv": [
            sys.executable, "-m", "scripts.benchmark_training", "--run-dir", str(run_dir),
            "--output-dir", str(output_dir), "--seed", str(seed), "--games", str(games),
        ] + (["--rendered-prefix"] if rendered_prefix else []),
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
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    if before != after:
        raise RuntimeError("Training artifacts changed during evaluation; stop training and retry.")
    if validate_run(run_dir, rendered_prefix=rendered_prefix) != (settings, checkpoints):
        raise RuntimeError("Training artifacts changed during evaluation; stop training and retry.")
    first, last = rows[0], rows[-1]
    (output_dir / "summary.txt").write_text(
        f"Source: {'rendered run, stopped by operator' if rendered_prefix else 'completed headless run'}\n"
        f"Configured generations: {settings['generations'] if settings['generations'] is not None else 'unbounded'}\n"
        f"Fully validated generations evaluated: {len(rows)}\n"
        f"Unvalidated metrics generations excluded: {len(_generations(run_dir / 'metrics.csv')) - len(rows)}\n"
        f"Fixed evaluation suite: {games} games per generation; seed {seed}\n"
        f"Generation {first['generation']}: {first['wins']} wins, {first['losses']} losses, {first['ties']} ties\n"
        f"Generation {last['generation']}: {last['wins']} wins, {last['losses']} losses, {last['ties']} ties\n"
        "Each generation is a fitness winner, not necessarily a best-ever model.\n"
        "A fixed suite and one training seed do not establish reliability or generalization.\n",
        encoding="utf-8",
    )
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
    parser.add_argument(
        "--rendered-prefix", action="store_true",
        help="evaluate the validated prefix of a rendered run; only use after the window has closed",
    )
    args = parser.parse_args(argv)
    benchmark(args.run_dir, args.output_dir, seed=args.seed, games=args.games, rendered_prefix=args.rendered_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Validate benchmark inputs and render benchmark charts."""

import csv
import html
import json
from pathlib import Path


def _generations(path: Path) -> list[int]:
    """Read generation numbers from a run's CSV artifact."""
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



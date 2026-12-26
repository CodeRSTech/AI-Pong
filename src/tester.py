"""
Visualize the elite from a saved run or a specified PyTorch checkpoint.
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from src.components.serves import spawn_bounds
from src.ga.player import IndividualPlayer
from src.game import Game
from src.timing import valid_timing
from src.utils import logger
from src.variables import VARIABLES, validate_difficulty, validate_paddle_width


@dataclass(frozen=True)
class PlaybackSettings:
    """Simulation settings used to play a checkpoint."""

    fps: float
    speed: float
    steps_per_frame: int
    width: int
    height: int
    paddle_width: float
    difficulty: float


def load_playback_settings(checkpoint: Path) -> PlaybackSettings:
    """Read the associated run settings, falling back only for missing fields.

    Args:
        checkpoint: Elite checkpoint in a run directory or its checkpoints folder.

    Returns:
        Validated simulation settings for playback.

    Raises:
        ValueError: If a settings file is malformed or contains invalid values.
    """
    run_dir = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    settings_path = run_dir / "settings.json"
    has_settings = settings_path.is_file()
    if has_settings:
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid settings file '{settings_path}': {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Invalid settings file '{settings_path}': expected a JSON object.")
    elif settings_path.exists():
        raise ValueError(f"Invalid settings file '{settings_path}': expected a regular file.")
    else:
        data = {}
        logger.warning("No run settings found at '{}'; using current playback defaults.", settings_path)

    variables = data.get("variables", {})
    spawn = data.get("spawn", {})
    if not isinstance(variables, dict) or not isinstance(spawn, dict):
        raise ValueError(f"Invalid settings file '{settings_path}': variables and spawn must be objects.")

    missing = []

    def value(source: dict, key: str, default: str):
        if key in source:
            return source[key]
        missing.append(key)
        return VARIABLES[default]

    fps = value(data, "fps", "FPS")
    speed = value(data, "speed", "SPEED")
    steps_per_frame = value(data, "steps_per_frame", "STEPS_PER_FRAME")
    width = value(variables, "WIDTH", "WIDTH")
    height = value(variables, "HEIGHT", "HEIGHT")
    paddle_width = value(variables, "PADDLE_WIDTH", "PADDLE_WIDTH")
    if "difficulty" in spawn:
        difficulty = spawn["difficulty"]
    else:
        difficulty = value(variables, "DIFFICULTY", "DIFFICULTY")
    if has_settings and missing:
        logger.warning("Settings in '{}' omit {}; using current defaults for those fields.",
                       settings_path, ", ".join(missing))

    values = (fps, speed, steps_per_frame, width, height, paddle_width, difficulty)
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
           for item in values):
        raise ValueError(f"Invalid settings file '{settings_path}': playback values must be finite numbers.")
    if (not isinstance(steps_per_frame, int) or not isinstance(width, int) or not isinstance(height, int)
            or width <= 0 or height <= 0 or not valid_timing(fps, speed, steps_per_frame)):
        raise ValueError(f"Invalid settings file '{settings_path}': invalid timing or court dimensions.")
    try:
        validate_difficulty(difficulty)
        validate_paddle_width(paddle_width, width)
    except ValueError as exc:
        raise ValueError(f"Invalid settings file '{settings_path}': {exc}") from exc
    return PlaybackSettings(fps, speed, steps_per_frame, width, height, paddle_width, difficulty)


def find_latest_checkpoint(runs_dir: Path = Path("runs")) -> Path:
    """Find the newest run's elite model, retaining support for legacy output."""
    candidates = list(runs_dir.glob("*/elite_model.pt"))
    if candidates:
        return max(
            candidates,
            key=lambda path: (path.parent.name, path.stat().st_mtime_ns),
        )

    legacy_checkpoint = Path("elite_model.pt")
    if legacy_checkpoint.is_file():
        return legacy_checkpoint
    raise FileNotFoundError(
        f"No elite checkpoint found under '{runs_dir}' or in the current directory. "
        "Train a model with 'python -m src.main' first, or provide --checkpoint."
    )


def load_player(checkpoint_path: Path | None = None, runs_dir: Path = Path("runs")) -> IndividualPlayer:
    """Load an elite player from an explicit checkpoint or the latest run."""
    checkpoint = checkpoint_path if checkpoint_path is not None else find_latest_checkpoint(runs_dir)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint '{checkpoint}' does not exist.")

    player = IndividualPlayer()
    player.neural_net.load_weights(str(checkpoint))
    return player


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Watch an AI-Pong elite checkpoint.")
    parser.add_argument("--checkpoint", type=Path, help="path to a model weights file")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="training runs root to search (default: runs)")
    parser.add_argument("--no-sound", action="store_true",
                        help="disable generated gameplay sound effects")
    parser.add_argument("--difficulty", type=float, default=None,
                        help="override saved serve and CPU difficulty, from 0 (easiest) to 10")
    parser.add_argument("--paddle-width", type=float, default=None,
                        help="override both paddles' saved width in pixels")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)
    if args.difficulty is not None:
        try:
            validate_difficulty(args.difficulty)
        except ValueError as exc:
            parser.error(str(exc))
    checkpoint = args.checkpoint if args.checkpoint is not None else find_latest_checkpoint(args.runs_dir)
    players = [load_player(checkpoint)]
    settings = load_playback_settings(checkpoint)
    paddle_width = settings.paddle_width
    if args.paddle_width is not None:
        try:
            validate_paddle_width(args.paddle_width, settings.width)
        except ValueError as exc:
            parser.error(str(exc))
        if args.paddle_width != paddle_width:
            logger.warning("Playback paddle width {} overrides the saved or default width {}.",
                           args.paddle_width, paddle_width)
        paddle_width = args.paddle_width
    difficulty = settings.difficulty
    if args.difficulty is not None:
        if args.difficulty != difficulty:
            logger.warning("Playback difficulty {} overrides the saved or default difficulty {}.",
                           args.difficulty, difficulty)
        difficulty = args.difficulty
    game = Game(
        players, width=settings.width, height=settings.height, fps=settings.fps, timeout=-1,
        speed=settings.speed, steps_per_frame=settings.steps_per_frame,
        paddle_width=paddle_width, sound_enabled=not args.no_sound, difficulty=difficulty,
    )
    geometry = game.zones[0].serve_geometry
    requested = 1 - difficulty / 10
    effective = spawn_bounds(geometry, 1).effective_serve_forgiveness
    if effective < requested - 1e-12:
        logger.warning("Serve forgiveness is clamped to {:.2%} by the court geometry.", effective)
    game.display_score = True
    try:
        game.start()
    except KeyboardInterrupt:
        logger.info("Game interrupted by user.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

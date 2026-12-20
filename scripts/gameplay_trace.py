"""Capture and validate offline, checkpoint-driven gameplay traces."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from scripts.gameplay_trace_validation import MAX_TRACE_STEPS, TRACE_SCHEMA, _finite, load_trace, validate_trace
from src.ga.player import ACTION_LABELS, OBSERVATION_LABELS
from src.ga.activations import activation_name
from src.ga.player_state import PlayerScores
from src.game import Game
from src.tester import load_player
from src.timing import simulation_delta
from src.variables import VARIABLES


def _state(zone, scores: PlayerScores) -> dict:
    """Capture a zone and its player scores in the trace's serialized shape."""
    ball = zone.ball
    ai = zone.ai_paddle
    cpu = zone.cpu_paddle
    result = {
        "ball": {
            "x": ball.pos_x, "y": ball.pos_y,
            "vx": ball.speed.x, "vy": ball.speed.y,
            "width": ball.width, "height": ball.height,
        },
        "ai_paddle": {
            "x": ai.pos_x, "y": ai.pos_y,
            "width": ai.width, "height": ai.height,
        },
        "cpu_paddle": {
            "x": cpu.pos_x, "y": cpu.pos_y,
            "width": cpu.width, "height": cpu.height,
        },
        "scores": {key: int(value) for key, value in scores.as_dict().items()},
    }
    for entity, values in result.items():
        if entity == "scores":
            continue
        for key, value in values.items():
            _finite(value, f"{entity}.{key}")
    return result


def _activation_name(module) -> str:
    try:
        return activation_name(module)
    except KeyError as error:
        raise ValueError(f"Unsupported checkpoint activation: {type(module).__name__}") from error


def _network_parameters(player) -> tuple[list[int], list[str], list[dict]]:
    layers = player.neural_net.layers
    if not layers:
        raise ValueError("Checkpoint contains no network layers.")
    sizes = [layers[0][0].in_features]
    activations = []
    parameters = []
    for layer in layers:
        linear = layer[0]
        if linear.in_features != sizes[-1]:
            raise ValueError("Checkpoint layers have incompatible input/output dimensions.")
        sizes.append(linear.out_features)
        activations.append(_activation_name(layer[1]))
        weights = linear.weight.detach().cpu().numpy()
        biases = linear.bias.detach().cpu().numpy()
        if weights.shape != (linear.out_features, linear.in_features):
            raise ValueError("Checkpoint weight matrix dimensions do not match its layer.")
        if biases.shape != (linear.out_features,):
            raise ValueError("Checkpoint bias vector dimensions do not match its layer.")
        if not np.isfinite(weights).all() or not np.isfinite(biases).all():
            raise ValueError("Checkpoint parameters contain nonfinite values.")
        parameters.append({
            "weights": weights.tolist(),
            "biases": biases.tolist(),
        })
    if sizes[0] != len(OBSERVATION_LABELS) or sizes[-1] != len(ACTION_LABELS):
        raise ValueError(
            "Checkpoint input/output dimensions do not match the current observation/action labels."
        )
    return sizes, activations, parameters


@contextmanager
def _isolated_rngs(seed: int):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _project_version() -> str:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"))
    return match.group(1) if match else "unknown"


def capture_trace(
    checkpoint: Path,
    *,
    seed: int,
    steps: int,
    run_id: str = "unknown",
    generation: int | str = "unknown",
    validation: dict | str = "unknown",
    step_delta: float | None = None,
) -> dict:
    """Capture individual physical transitions from one selected checkpoint."""
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Scenario seed must be an integer between 0 and 2**32 - 1.")
    if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= MAX_TRACE_STEPS:
        raise ValueError(f"Step count must be between 1 and {MAX_TRACE_STEPS}.")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint '{checkpoint}' does not exist.")

    fps = float(VARIABLES["FPS"])
    speed = float(VARIABLES["SPEED"])
    steps_per_frame = int(VARIABLES["STEPS_PER_FRAME"])
    delta = (
        simulation_delta(fps, speed, steps_per_frame)
        if step_delta is None else float(step_delta)
    )
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("Step delta must be a finite positive value.")

    checkpoint_bytes = checkpoint.read_bytes()
    checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    with tempfile.TemporaryDirectory(prefix="ai-pong-trace-checkpoint-") as temp_dir:
        snapshot = Path(temp_dir) / "checkpoint.pt"
        snapshot.write_bytes(checkpoint_bytes)
        with _isolated_rngs(seed):
            player = load_player(snapshot)
            sizes, activations, parameters = _network_parameters(player)
            game = Game(
                [player],
                width=VARIABLES["WIDTH"],
                height=VARIABLES["HEIGHT"],
                fps=fps,
                timeout=-1,
                speed=speed,
                steps_per_frame=steps_per_frame,
                paddle_width=80,
            )
            game._ensure_brain()
            zone = game.zones[0]
            records = []
            for index in range(steps):
                pre_state = _state(zone, player.scores)
                observations = player.look(zone).astype(np.float32)
                single_action = player.think(observations)[0].astype(bool)
                cached_activations = [
                    np.asarray(values[0], dtype=np.float64).copy()
                    for values in player.neural_net.last_activations
                ]
                batched_inputs = observations.reshape(1, -1)
                batched_action = game.batched_brain.predict_batch(batched_inputs)[0].astype(bool)
                if not np.array_equal(single_action, batched_action):
                    raise RuntimeError(
                        f"Single and batched model actions differ at decision {index}."
                    )
                if not np.all(np.isfinite(observations)) or any(
                    not np.isfinite(values).all() for values in cached_activations
                ):
                    raise ValueError(f"Nonfinite inference data at decision {index}.")
                ball_before = pre_state["ball"]
                score_before = player.scores.as_dict()
                game.step_physical(delta)
                post_state = _state(zone, player.scores)
                ball_after = post_state["ball"]
                records.append({
                    "index": index,
                    "simulation_time_before": index * delta,
                    "simulation_time_after": (index + 1) * delta,
                    "pre_state": pre_state,
                    "observations": observations.astype(float).tolist(),
                    "activations": [values.astype(float).tolist() for values in cached_activations],
                    "actions": batched_action.tolist(),
                    "post_state": post_state,
                    "events": {
                        "wall_bounce": bool(
                            (
                                ball_before["x"] + ball_before["width"] / 2 > game.play_width
                                or ball_before["x"] - ball_before["width"] / 2 < 0
                            )
                            and ball_before["vx"] * ball_after["vx"] < 0
                        ),
                        "player_paddle_hit": (
                            post_state["scores"]["Player Hits"]
                            > score_before["Player Hits"]
                        ),
                        "cpu_paddle_hit": (
                            post_state["scores"]["CPU Hits"]
                            > score_before["CPU Hits"]
                        ),
                        "score_changed": (
                            post_state["scores"]["Player"] != score_before["Player"]
                            or post_state["scores"]["CPU"] != score_before["CPU"]
                        ),
                        "ai_paddle_displacement": (
                            post_state["ai_paddle"]["x"] - pre_state["ai_paddle"]["x"]
                        ),
                        "cpu_paddle_displacement": (
                            post_state["cpu_paddle"]["x"] - pre_state["cpu_paddle"]["x"]
                        ),
                    },
                })

    trace = {
        "schema": TRACE_SCHEMA,
        "metadata": {
            "project": "AI-Pong",
            "project_version": _project_version(),
            "checkpoint": {
                "sha256": checkpoint_sha256,
                "source_name": checkpoint.name,
            },
            "scenario_seed": seed,
            "requested_steps": steps,
            "step_delta_seconds": delta,
            "court": {
                "width": VARIABLES["WIDTH"],
                "height": VARIABLES["HEIGHT"],
                "coordinate_origin": "top-left",
                "positive_y_direction": "down",
            },
            "timing": {
                "step_kind": "physical_decision_without_fast_forward_scheduling",
                "fps": fps,
                "speed": speed,
                "steps_per_frame": steps_per_frame,
                "timeout": -1,
                "paddle_width": 80,
            },
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
            },
            "provenance": {
                "run_id": run_id,
                "generation": generation,
                "validation": validation,
            },
        },
        "model": {
            "layer_sizes": sizes,
            "activations": activations,
            "observation_labels": list(OBSERVATION_LABELS),
            "action_labels": list(ACTION_LABELS),
            "parameters": parameters,
        },
        "decisions": records,
    }
    return validate_trace(trace)


def write_trace(trace: dict, destination: Path) -> Path:
    validate_trace(trace)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(trace, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination

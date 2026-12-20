"""Validate and load versioned gameplay traces independently of capture."""

import json
import math
import re
from pathlib import Path

import numpy as np

from src.ga.player import ACTION_LABELS, OBSERVATION_LABELS

TRACE_SCHEMA = "ai-pong-gameplay-trace-v2"
MAX_TRACE_STEPS = 1000


def _finite(value, description: str) -> None:
    """Reject nonnumeric and nonfinite values in trace data."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{description} must contain only finite numeric values.")


def _observations(state: dict, width: float, height: float) -> np.ndarray:
    """Independently reconstruct observations for trace validation."""
    ball = state["ball"]
    paddle = state["ai_paddle"]
    speed = math.hypot(ball["vx"], ball["vy"])
    if speed == 0:
        raise ValueError("A gameplay trace cannot record a zero-speed ball observation.")
    return np.asarray([
        (ball["x"] - paddle["x"]) / width,
        (ball["y"] - paddle["y"]) / height,
        (paddle["x"] * 2 - width) / width,
        (ball["x"] * 2 - width) / width,
        (ball["y"] * 2 - height) / height,
        ball["vx"] / speed,
        ball["vy"] / speed,
    ], dtype=np.float32)


def validate_trace(trace: dict) -> dict:
    """Reject malformed, mismatched, or nonfinite traces before scene rendering."""
    if isinstance(trace, dict) and trace.get("schema") == "ai-pong-gameplay-trace-v1":
        raise ValueError("Legacy two-output gameplay traces are incompatible; recapture with a new checkpoint.")
    if not isinstance(trace, dict) or trace.get("schema") != TRACE_SCHEMA:
        raise ValueError(f"Trace schema must be {TRACE_SCHEMA!r}.")
    metadata = trace.get("metadata")
    model = trace.get("model")
    decisions = trace.get("decisions")
    if not isinstance(metadata, dict) or not isinstance(model, dict):
        raise ValueError("Trace metadata and model must be objects.")
    if not isinstance(decisions, list) or not 1 <= len(decisions) <= MAX_TRACE_STEPS:
        raise ValueError(f"Trace must contain 1 to {MAX_TRACE_STEPS} decisions.")
    sizes = model.get("layer_sizes")
    parameters = model.get("parameters")
    activations = model.get("activations")
    if (
        model.get("observation_labels") != list(OBSERVATION_LABELS)
        or model.get("action_labels") != list(ACTION_LABELS)
    ):
        raise ValueError("Trace model labels do not match current observation/action labels.")
    if (
        not isinstance(sizes, list)
        or len(sizes) < 2
        or any(
            not isinstance(size, int) or isinstance(size, bool) or size < 1
            for size in sizes
        )
        or not isinstance(parameters, list)
        or len(parameters) != len(sizes) - 1
        or not isinstance(activations, list)
        or len(activations) != len(parameters)
        or any(name not in ("tanh", "ReLU", "sigmoid") for name in activations)
        or activations[-1] != "sigmoid"
    ):
        raise ValueError("Trace model architecture or parameters are malformed.")
    if sizes[0] != len(OBSERVATION_LABELS) or sizes[-1] != len(ACTION_LABELS):
        raise ValueError("Trace model dimensions do not match current observation/action labels.")

    for index, (layer, source_size, target_size) in enumerate(
        zip(parameters, sizes, sizes[1:])
    ):
        try:
            weights = np.asarray(layer["weights"], dtype=float)
            biases = np.asarray(layer["biases"], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Trace parameters for layer {index} are malformed.") from error
        if weights.shape != (target_size, source_size) or biases.shape != (target_size,):
            raise ValueError(f"Trace parameter dimensions are invalid for layer {index}.")
        if not np.isfinite(weights).all() or not np.isfinite(biases).all():
            raise ValueError(f"Trace parameters for layer {index} are nonfinite.")

    court = metadata.get("court")
    if not isinstance(court, dict):
        raise ValueError("Trace court settings are missing.")
    width = court.get("width")
    height = court.get("height")
    if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
        raise ValueError("Trace court dimensions are missing.")
    if isinstance(width, bool) or isinstance(height, bool) or width <= 0 or height <= 0:
        raise ValueError("Trace court dimensions must be positive.")
    timing = metadata.get("timing")
    checkpoint = metadata.get("checkpoint")
    if not isinstance(timing, dict) or not isinstance(checkpoint, dict):
        raise ValueError("Trace timing and checkpoint provenance are missing.")
    try:
        speed = timing["speed"]
        step_delta = metadata["step_delta_seconds"]
    except KeyError as error:
        raise ValueError("Trace timing metadata is incomplete.") from error
    _finite(speed, "Trace game speed")
    _finite(step_delta, "Trace step delta")
    if speed <= 0 or step_delta <= 0:
        raise ValueError("Trace speed and step delta must be positive.")
    if not isinstance(checkpoint.get("sha256"), str) or not re.fullmatch(
        r"[0-9a-f]{64}", checkpoint["sha256"]
    ):
        raise ValueError("Trace checkpoint SHA-256 is malformed.")

    previous_post_state = None
    previous_time = None
    for index, record in enumerate(decisions):
        if not isinstance(record, dict):
            raise ValueError(f"Trace decision {index} must be an object.")
        if record.get("index") != index:
            raise ValueError("Trace decisions must have consecutive zero-based indices.")
        try:
            observation = np.asarray(record["observations"], dtype=float)
            output_actions = record["actions"]
            layer_values = record["activations"]
            pre = record["pre_state"]
            post = record["post_state"]
            observed_from_state = _observations(pre, width, height)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            raise ValueError(f"Trace decision {index} is malformed.") from error
        if observation.shape != (sizes[0],) or not np.isfinite(observation).all():
            if observation.shape != (sizes[0],):
                raise ValueError(f"Trace observations have invalid dimensions at decision {index}.")
            raise ValueError(f"Trace observations are nonfinite at decision {index}.")
        if not np.allclose(observation, observed_from_state, rtol=1e-6, atol=1e-6):
            raise ValueError(f"Trace observations disagree with state at decision {index}.")
        if not isinstance(layer_values, list) or len(layer_values) != len(sizes):
            raise ValueError(f"Trace activations are invalid at decision {index}.")
        try:
            activation_arrays = [
                np.asarray(values, dtype=float) for values in layer_values
            ]
        except (TypeError, ValueError) as error:
            raise ValueError(f"Trace activations are invalid at decision {index}.") from error
        if any(
            values.shape != (size,)
            for values, size in zip(activation_arrays, sizes)
        ):
            raise ValueError(f"Trace activation dimensions are invalid at decision {index}.")
        if any(not np.isfinite(values).all() for values in activation_arrays):
            raise ValueError(f"Trace activations are nonfinite at decision {index}.")
        if not np.allclose(activation_arrays[0], observation, rtol=1e-6, atol=1e-6):
            raise ValueError(f"Trace input activation disagrees at decision {index}.")
        computed = observation
        for layer_index, (layer, activation_name) in enumerate(
            zip(parameters, activations)
        ):
            weights = np.asarray(layer["weights"], dtype=float)
            biases = np.asarray(layer["biases"], dtype=float)
            computed = computed @ weights.T + biases
            if activation_name == "tanh":
                computed = np.tanh(computed)
            elif activation_name == "ReLU":
                computed = np.maximum(computed, 0)
            else:
                computed = 1 / (1 + np.exp(-np.clip(computed, -709, 709)))
            if not np.allclose(
                computed, activation_arrays[layer_index + 1], rtol=1e-5, atol=1e-6
            ):
                raise ValueError(
                    f"Trace activations disagree with checkpoint parameters at "
                    f"decision {index}, layer {layer_index}."
                )
        if (
            not isinstance(output_actions, list)
            or len(output_actions) != len(ACTION_LABELS)
            or any(type(action) is not bool for action in output_actions)
        ):
            raise ValueError(f"Trace actions are invalid at decision {index}.")
        if output_actions != (activation_arrays[-1] > 0.5).tolist():
            raise ValueError(f"Trace action does not match sigmoid outputs at decision {index}.")
        required_fields = {
            "ball": {"x", "y", "vx", "vy", "width", "height"},
            "ai_paddle": {"x", "y", "width", "height"},
            "cpu_paddle": {"x", "y", "width", "height"},
        }
        for state_name, state in (("pre_state", pre), ("post_state", post)):
            if not isinstance(state, dict):
                raise ValueError(f"{state_name} must be an object at decision {index}.")
            for entity_name in ("ball", "ai_paddle", "cpu_paddle"):
                entity = state.get(entity_name)
                if not isinstance(entity, dict):
                    raise ValueError(f"{state_name}.{entity_name} is missing at decision {index}.")
                if not required_fields[entity_name].issubset(entity):
                    raise ValueError(
                        f"{state_name}.{entity_name} is incomplete at decision {index}."
                    )
                for field in required_fields[entity_name]:
                    _finite(
                        entity[field],
                        f"decision {index} {state_name}.{entity_name}.{field}",
                    )
            scores = state.get("scores")
            if not isinstance(scores, dict) or not {
                "Player", "CPU", "Player Hits", "CPU Hits"
            }.issubset(scores):
                raise ValueError(f"{state_name}.scores is incomplete at decision {index}.")
            for score_name, value in scores.items():
                _finite(value, f"decision {index} {state_name}.scores.{score_name}")
        try:
            time_before = float(record["simulation_time_before"])
            time_after = float(record["simulation_time_after"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Trace simulation times are invalid at decision {index}.") from error
        if (
            not math.isfinite(time_before)
            or not math.isfinite(time_after)
            or time_after <= time_before
            or (previous_time is not None and time_before != previous_time)
        ):
            raise ValueError(f"Trace simulation times are invalid at decision {index}.")
        if previous_post_state is not None and pre != previous_post_state:
            raise ValueError(f"Trace state continuity breaks before decision {index}.")
        events = record.get("events")
        required_events = {
            "wall_bounce",
            "player_paddle_hit",
            "cpu_paddle_hit",
            "score_changed",
            "ai_paddle_displacement",
            "cpu_paddle_displacement",
        }
        if not isinstance(events, dict) or not required_events.issubset(events):
            raise ValueError(f"Trace events are incomplete at decision {index}.")
        for event_name in (
            "wall_bounce", "player_paddle_hit", "cpu_paddle_hit", "score_changed"
        ):
            if type(events[event_name]) is not bool:
                raise ValueError(f"Trace event {event_name} is invalid at decision {index}.")
        ai_displacement = events["ai_paddle_displacement"]
        cpu_displacement = events["cpu_paddle_displacement"]
        _finite(ai_displacement, f"decision {index} AI displacement")
        _finite(cpu_displacement, f"decision {index} CPU displacement")
        if not math.isclose(
            ai_displacement, post["ai_paddle"]["x"] - pre["ai_paddle"]["x"], abs_tol=1e-6
        ) or not math.isclose(
            cpu_displacement,
            post["cpu_paddle"]["x"] - pre["cpu_paddle"]["x"],
            abs_tol=1e-6,
        ):
            raise ValueError(f"Trace paddle displacement disagrees with states at decision {index}.")
        if events["player_paddle_hit"] != (
            post["scores"]["Player Hits"] > pre["scores"]["Player Hits"]
        ) or events["cpu_paddle_hit"] != (
            post["scores"]["CPU Hits"] > pre["scores"]["CPU Hits"]
        ) or events["score_changed"] != (
            post["scores"]["Player"] != pre["scores"]["Player"]
            or post["scores"]["CPU"] != pre["scores"]["CPU"]
        ):
            raise ValueError(f"Trace events disagree with scores at decision {index}.")
        previous_post_state = post
        previous_time = time_after
    return trace


def load_trace(path: Path) -> dict:
    """Load a trace file and run its structural and numerical checks."""
    try:
        trace = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read gameplay trace '{path}': {error}") from error
    return validate_trace(trace)



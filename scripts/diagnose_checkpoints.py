"""Summarize short, seeded gameplay traces from explicitly chosen checkpoints."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from scripts.gameplay_trace import MAX_TRACE_STEPS, capture_trace


def diagnose(checkpoints: list[Path], seeds: list[int], steps: int) -> dict:
    if not checkpoints or not seeds:
        raise ValueError("Provide at least one checkpoint and one seed.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Scenario seeds must be unique.")
    if not 1 <= steps <= MAX_TRACE_STEPS:
        raise ValueError(f"Steps must be between 1 and {MAX_TRACE_STEPS}.")
    runs = []
    for checkpoint in checkpoints:
        for seed in seeds:
            trace = capture_trace(checkpoint, seed=seed, steps=steps)
            decisions = trace["decisions"]
            actions = {"left": 0, "right": 0, "both": 0, "neither": 0}
            misses = []
            last_crossing = None
            for record in decisions:
                left, right = record["actions"]
                action = "both" if left and right else "left" if left else "right" if right else "neither"
                actions[action] += 1
                pre, post = record["pre_state"], record["post_state"]
                ball, paddle = pre["ball"], pre["ai_paddle"]
                if (
                    ball["vy"] > 0
                    and ball["x"] - ball["width"] / 2 >= 0
                    and ball["x"] + ball["width"] / 2 <= trace["metadata"]["court"]["width"]
                    and ball["y"] + ball["height"] / 2 <= trace["metadata"]["court"]["height"]
                    and ball["y"] + ball["height"] / 2 >= paddle["y"] - paddle["height"] / 2
                    and ball["y"] - ball["height"] / 2 <= paddle["y"] + paddle["height"] / 2
                    and not record["events"]["player_paddle_hit"]
                ):
                    paddle_x = post["ai_paddle"]["x"]
                    last_crossing = {
                        "decision": record["index"],
                        "ball_x": ball["x"],
                        "paddle_x_after_action": paddle_x,
                        "horizontal_gap": max(0.0, abs(ball["x"] - paddle_x) -
                                              (ball["width"] + paddle["width"]) / 2),
                        "action": action,
                    }
                if post["scores"]["CPU"] > pre["scores"]["CPU"]:
                    misses.append({
                        "decision": record["index"],
                        "ball_x_at_border": pre["ball"]["x"],
                        "paddle_x_after_action": post["ai_paddle"]["x"],
                        "paddle_width": pre["ai_paddle"]["width"],
                        "last_action": action,
                        "last_paddle_height_crossing": last_crossing,
                    })
                    last_crossing = None
                elif record["events"]["player_paddle_hit"] or post["scores"]["Player"] > pre["scores"]["Player"]:
                    last_crossing = None
            final = decisions[-1]["post_state"]["scores"]
            runs.append({
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": trace["metadata"]["checkpoint"]["sha256"],
                "seed": seed,
                "steps": steps,
                "step_delta_seconds": trace["metadata"]["step_delta_seconds"],
                "player_score": final["Player"],
                "cpu_score": final["CPU"],
                "player_hits": final["Player Hits"],
                "cpu_hits": final["CPU Hits"],
                "actions": actions,
                "misses": misses,
            })
    return {
        "schema": "ai-pong-checkpoint-diagnostics-v1",
        "description": (
            "Short seeded traces, not full validation games. Miss positions are at the scoring border, "
            "after the ball has passed paddle height. The last recorded overlap at paddle height uses "
            "the ball position before collision checks and the paddle position after its action; "
            "a horizontal gap is descriptive, not a complete causal explanation."
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "platform": platform.platform(),
        },
        "trace_settings": {
            "court": trace["metadata"]["court"],
            "timing": trace["metadata"]["timing"],
        },
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--seed", action="append", type=int, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Output '{args.output}' already exists.")
    result = diagnose(args.checkpoint, args.seed, args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

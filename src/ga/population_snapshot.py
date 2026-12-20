"""Versioned, integrity-checked population snapshots.

Snapshots contain JSON metadata and one weights-only PyTorch file per member.
Publishing a snapshot never overwrites an existing directory.
"""

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import torch

from src.ga.player import IndividualPlayer
from src.ga.player_state import FitnessDecomposition, FitnessScores, PlayerScores


SNAPSHOT_VERSION = 1
PLAYER_FIELDS = (
    "origin", "source_uid", "parent_1_uid", "parent_2_uid", "crossover_cut_points",
    "age", "current_hit_streak", "max_hit_streak", "current_win_streak",
    "max_win_streak", "fit_scores", "scores", "fitness_decomposition",
    "fitness_variant", "movement_baseline_rate", "movement_physical_steps",
)
_PLAYER_RECORDS = {
    "scores": PlayerScores,
    "fit_scores": FitnessScores,
    "fitness_decomposition": FitnessDecomposition,
}


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_population_snapshot(
    destination: str | Path, population: list[IndividualPlayer], metadata: dict
) -> None:
    """Atomically publish a new snapshot without modifying existing snapshots.

    Args:
        destination: New directory for this snapshot, on the destination filesystem.
        population: Nonempty population in evaluation order.
        metadata: JSON-compatible caller metadata.

    Raises:
        ValueError: If the population or metadata is invalid.
        FileExistsError: If the destination already exists.
        OSError: If writing or publishing the snapshot fails.
    """
    destination = Path(destination)
    if not population:
        raise ValueError("Cannot save an empty population.")
    if not isinstance(metadata, dict):
        raise ValueError("Snapshot metadata must be an object.")
    if destination.exists():
        raise FileExistsError(f"Snapshot already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".population-staging-", dir=destination.parent))
    try:
        members = []
        seen = set()
        for index, player in enumerate(population):
            identifier = str(player.uid)
            try:
                uuid.UUID(identifier)
            except (ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid population member ID: {identifier!r}") from exc
            if identifier in seen:
                raise ValueError(f"Duplicate population member ID: {identifier}")
            seen.add(identifier)
            filename = f"member-{index:06d}.pt"
            path = staging / filename
            with path.open("wb") as file:
                torch.save({name: tensor.detach().cpu() for name, tensor in player.neural_net.state_dict().items()}, file)
                file.flush()
                os.fsync(file.fileno())
            members.append({
                "uid": identifier,
                "weights": filename,
                "sha256": _digest(path),
                "state": {
                    field: (
                        getattr(player, field).as_dict()
                        if field in _PLAYER_RECORDS and getattr(player, field) is not None
                        else getattr(player, field)
                    )
                    for field in PLAYER_FIELDS
                },
            })
        manifest = {"version": SNAPSHOT_VERSION, "metadata": metadata, "members": members}
        try:
            encoded = json.dumps(manifest, allow_nan=False, indent=2) + "\n"
        except (TypeError, ValueError) as exc:
            raise ValueError("Snapshot metadata and player state must be valid JSON.") from exc
        with (staging / "manifest.json").open("w", encoding="utf-8", newline="\n") as file:
            file.write(encoded)
            file.flush()
            os.fsync(file.fileno())
        # Loading creates neural networks; verification must not advance training RNG.
        with torch.random.fork_rng(devices=[]):
            load_population_snapshot(staging)
        os.rename(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_population_snapshot(source: str | Path) -> tuple[list[IndividualPlayer], dict]:
    """Load a versioned population, rejecting corrupt or incompatible weights.

    The manifest and weights must come from a trusted source. PyTorch is
    restricted to weights-only loading; member filenames cannot escape the
    snapshot directory.

    Args:
        source: Directory containing ``manifest.json`` and member weight files.

    Returns:
        Players in manifest order and the metadata object.

    Raises:
        ValueError: If the manifest, identifiers, weights, or metadata are invalid.
        OSError: If a snapshot file cannot be read.
    """
    source = Path(source)
    try:
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid population manifest in {source}") from exc
    if not isinstance(manifest, dict) or manifest.get("version") != SNAPSHOT_VERSION:
        raise ValueError("Unsupported population snapshot version.")
    members = manifest.get("members")
    metadata = manifest.get("metadata")
    if not isinstance(members, list) or not members or not isinstance(metadata, dict):
        raise ValueError("Snapshot must contain members and object metadata.")
    players = []
    seen = set()
    for member in members:
        if not isinstance(member, dict):
            raise ValueError("Invalid population member record.")
        identifier, filename, digest, state = (
            member.get("uid"), member.get("weights"), member.get("sha256"), member.get("state")
        )
        try:
            identifier = str(uuid.UUID(identifier))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid population member ID.") from exc
        if identifier in seen:
            raise ValueError(f"Duplicate population member ID: {identifier}")
        seen.add(identifier)
        if (
            not isinstance(filename, str) or Path(filename).name != filename
            or not filename.startswith("member-") or not filename.endswith(".pt")
            or not isinstance(digest, str) or not isinstance(state, dict)
            or set(state) != set(PLAYER_FIELDS)
        ):
            raise ValueError(f"Invalid record for population member {identifier}.")
        path = source / filename
        if path.is_symlink() or _digest(path) != digest:
            raise ValueError(f"Invalid weights or checksum for population member {identifier}.")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        player = IndividualPlayer()
        try:
            player.neural_net.load_state_dict(weights, strict=True)
        except (RuntimeError, TypeError, KeyError) as exc:
            raise ValueError(f"Incompatible weights for population member {identifier}.") from exc
        if any(not torch.isfinite(value).all() for value in player.neural_net.state_dict().values()):
            raise ValueError(f"Non-finite weights for population member {identifier}.")
        player.uid = uuid.UUID(identifier)
        for field in PLAYER_FIELDS:
            value = state[field]
            if field == "crossover_cut_points" and value is not None:
                value = tuple(value)
            elif field in _PLAYER_RECORDS and value is not None:
                value = _PLAYER_RECORDS[field].from_dict(value)
            setattr(player, field, value)
        players.append(player)
    return players, metadata

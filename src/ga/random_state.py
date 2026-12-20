"""Capture and restore the random streams used by population training."""

import base64
import binascii
import random

import numpy as np
import torch


def capture_random_state() -> dict:
    """Return JSON-compatible Python, NumPy, PyTorch, and CUDA RNG state."""
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": _encode_tensor(torch.random.get_rng_state()),
        "cuda": (
            [_encode_tensor(state) for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available() else []
        ),
    }


def _encode_tensor(state: torch.Tensor) -> str:
    return base64.b64encode(state.cpu().numpy().tobytes()).decode("ascii")


def _decode_tensor(encoded: str) -> torch.Tensor:
    if not isinstance(encoded, str):
        raise ValueError("Invalid PyTorch random state.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid PyTorch random state.") from exc
    return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy())


def _tuple_tree(value):
    return tuple(_tuple_tree(item) for item in value) if isinstance(value, (list, tuple)) else value


def restore_random_state(state: dict) -> None:
    """Restore a captured state after validating it without changing global RNGs.

    CUDA state requires the same number of available devices as the source.
    Restore on a different device or PyTorch version is not guaranteed to
    reproduce the original sequence.

    Args:
        state: State returned by :func:`capture_random_state`, possibly
            round-tripped through JSON.

    Raises:
        ValueError: If a state is malformed or the CUDA device count differs.
    """
    if not isinstance(state, dict) or set(state) != {"python", "numpy", "torch", "cuda"}:
        raise ValueError("Invalid training random state.")
    try:
        python_state = _tuple_tree(state["python"])
        random.Random().setstate(python_state)
        numpy_state = state["numpy"]
        keys = numpy_state["keys"]
        if (
            numpy_state["algorithm"] != "MT19937"
            or not isinstance(keys, list)
            or len(keys) != 624
            or any(isinstance(key, bool) or not isinstance(key, int) or not 0 <= key < 2**32 for key in keys)
        ):
            raise ValueError("Invalid NumPy random state.")
        numpy_tuple = (
            numpy_state["algorithm"], np.array(keys, dtype=np.uint32),
            numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"],
        )
        np.random.RandomState().set_state(numpy_tuple)
        torch_state = _decode_tensor(state["torch"])
        torch.Generator(device="cpu").set_state(torch_state)
        cuda_states = state["cuda"]
        if not isinstance(cuda_states, list):
            raise ValueError("Invalid CUDA random state.")
        device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if len(cuda_states) != device_count:
            raise ValueError("Checkpoint CUDA device count does not match the current environment.")
        decoded_cuda = [_decode_tensor(item) for item in cuda_states]
        for index, cuda_state in enumerate(decoded_cuda):
            torch.Generator(device=f"cuda:{index}").set_state(cuda_state)
    except (KeyError, TypeError, OverflowError, RuntimeError) as exc:
        raise ValueError("Invalid training random state.") from exc

    random.setstate(python_state)
    np.random.set_state(numpy_tuple)
    torch.random.set_rng_state(torch_state)
    if decoded_cuda:
        torch.cuda.set_rng_state_all(decoded_cuda)

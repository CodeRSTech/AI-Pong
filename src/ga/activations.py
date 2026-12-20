"""Names used to describe supported model activations in generated artifacts."""

_ACTIVATION_NAMES = {"Tanh": "tanh", "ReLU": "ReLU", "Sigmoid": "sigmoid"}


def activation_name(module) -> str:
    """Return the artifact name for an activation or raise KeyError if unsupported."""
    return _ACTIVATION_NAMES[type(module).__name__]

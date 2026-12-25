# Neural network

Each `IndividualPlayer` uses a fully connected **7 → 10 → 8 → 3** network:
seven input values, hidden layers of ten and eight neurons, and three action
outputs. The inputs are normalized ball-to-paddle distances, paddle and ball
positions, and the ball's normalized horizontal and vertical velocity. The
hidden layers use `tanh` and ReLU; the output layer uses sigmoid. Outputs
above 0.5 independently activate **Left**, **Stay**, and **Right**, in that
order. Stay overrides both directions. Otherwise, exactly one active direction
moves the paddle; both or neither leave it still. The network panel highlights
the effective action, including Stay when directions conflict or are absent.

!!! warning "Checkpoint compatibility"
    Compatible 7 → 10 → 8 → 3 Python checkpoints can be played. Five-neuron
    and older two-output checkpoints and population snapshots require matching
    code or retraining. The [homepage browser demo](../web-demo.md) still uses
    its legacy two-output model and action rules.

See [changing the network architecture](../network-customization.md) for a
step-by-step guide to changing hidden layers safely.

![The current network topology, input labels, layer sizes, and activations.](../images/neural-network.svg)

The diagram shows the current topology. Planned animations will explain
weighted contributions, activations, and action thresholds; the repository
does not yet provide a scene-rendering CLI or current gameplay clips.

The model is implemented with PyTorch's `nn.Linear` layers.
`BatchedPopulationBrain` stacks the individuals' weights and
biases, then evaluates them together using batched matrix multiplication.
This lets one forward pass evaluate all players at each simulation step.
PyTorch uses CUDA when available and otherwise runs on the CPU.

In the Arcade network panel, connection color indicates the weight's sign (blue
for positive, coral for negative), and line thickness indicates its magnitude.
Opacity shows the magnitude of the current signal: source-node activation
multiplied by the connection weight. Signals are scaled relative to the strongest
connection across the whole network in the current frame, so the strongest is
fully opaque and zero signals are transparent. Connections without available
source activations are hidden. Because the scale is relative, a connection's
opacity can change when another connection's signal changes.
Changing a hidden layer does not guarantee stronger signals or better play;
both require evaluation with trained models.

`NumPy` is used for observation arrays, while `PyTorch` stores and evaluates
the neural-network parameters.

## Modular gameplay explanations

The three additional Manim scenes are driven by one validated gameplay-trace
JSON file and one explicitly selected decision index:

| Scene               | Recorded information explained                                                                                               |
|---------------------|--------------------------------------------------------------------------------------------------------------------------------|
| `observations`      | The y-down court state and the seven observation formulas, with the actual input vector.                                     |
| `network-actions`   | That same input, checkpoint activations and signed weights, and the three sigmoid decisions and effective action.            |
| `actions-execution` | The matching action, measured paddle displacement, legal center bounds, CPU movement, and subsequent recorded states/events. |

These are independent modules rather than clips spliced from separate episodes.
The trace records checkpoint SHA-256, capture configuration and software
versions, parameter matrices/biases once, and pre-step/observation/activation/
action/post-step data per decision. Missing run, generation, and validation
provenance is explicitly marked `unknown`. The capture command requires a
specific checkpoint; it never selects the latest file from `runs/` and does
not change training or physics. See
[regenerating the diagrams and animations](animation-pipeline.md) for the
available commands, and [capturing gameplay traces](animation-pipeline.md#capturing-a-gameplay-trace)
for provenance and quality details.

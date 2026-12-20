"""Neural-network crossover and parameter mask construction."""

def crossover_neuron_masks(network, cut_points: tuple[int, int]) -> list[list[bool]]:
    """Map a half-open crossover interval onto each layer's output neurons."""
    if not network.layers:
        raise ValueError("Network must contain at least one layer.")

    try:
        start, end = cut_points
    except (TypeError, ValueError) as error:
        raise ValueError("cut_points must contain two increasing neuron indices.") from error

    total_neurons = sum(layer[0].out_features for layer in network.layers)
    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(end, int)
        or isinstance(end, bool)
        or start < 0
        or end <= start
        or end > total_neurons
    ):
        raise ValueError(
            f"cut_points must satisfy 0 <= start < end <= {total_neurons}."
        )

    masks = []
    neuron_offset = 0
    for layer in network.layers:
        out_features = layer[0].out_features
        masks.append([
            start <= neuron_offset + neuron_index < end
            for neuron_index in range(out_features)
        ])
        neuron_offset += out_features
    return masks


def crossover_parameter_masks(
    network, cut_points: tuple[int, int]
) -> tuple[list[list[list[bool]]], list[list[bool]]]:
    """Map selected neurons to the incoming-weight and bias parameters they inherit."""
    neuron_masks = crossover_neuron_masks(network, cut_points)
    weight_masks = []
    bias_masks = []
    previous_mask = None

    for layer, selected_rows in zip(network.layers, neuron_masks):
        linear = layer[0]
        if previous_mask is not None and len(previous_mask) != linear.in_features:
            raise ValueError("Network layers must have matching input/output dimensions.")
        weight_masks.append([
            [
                selected_rows[target_index]
                or (
                    previous_mask is not None
                    and previous_mask[source_index]
                )
                for source_index in range(linear.in_features)
            ]
            for target_index in range(linear.out_features)
        ])
        bias_masks.append(selected_rows.copy())
        previous_mask = selected_rows

    return weight_masks, bias_masks


def two_point_crossover(player_1, player_2, *, cut_points: tuple[int, int] | None = None):
    """
    Crossover contiguous neurons, including each selected neuron's outgoing
    weights in the following layer.
    """

    from copy import deepcopy

    from src.ga.player import IndividualPlayer
    import torch

    net1 = player_1.neural_net
    net2 = player_2.neural_net
    if not net1.layers or len(net1.layers) != len(net2.layers):
        raise ValueError("Parents must have matching neural-network architectures.")

    for layer1, layer2 in zip(net1.layers, net2.layers):
        linear1, linear2 = layer1[0], layer2[0]
        if linear1.weight.shape != linear2.weight.shape or type(layer1[1]) is not type(layer2[1]):
            raise ValueError("Parents must have matching neural-network architectures.")

    if cut_points is None:
        total_neurons = sum(layer[0].out_features for layer in net1.layers)
        cut_points = tuple(sorted(torch.randperm(total_neurons + 1)[:2].tolist()))
    weight_masks, bias_masks = crossover_parameter_masks(net1, cut_points)

    new_player = IndividualPlayer()
    new_net = deepcopy(net1)

    with torch.no_grad():
        for layer_index, (layer1, layer2, child_layer) in enumerate(
            zip(net1.layers, net2.layers, new_net.layers)
        ):
            parent1_linear = layer1[0]
            parent2_linear = layer2[0]
            child_linear = child_layer[0]
            child_linear.weight.copy_(parent1_linear.weight)
            child_linear.bias.copy_(parent1_linear.bias)
            weight_mask = torch.tensor(
                weight_masks[layer_index],
                dtype=torch.bool,
                device=child_linear.weight.device,
            )
            bias_mask = torch.tensor(
                bias_masks[layer_index],
                dtype=torch.bool,
                device=child_linear.bias.device,
            )
            child_linear.weight[weight_mask] = parent2_linear.weight[weight_mask]
            child_linear.bias[bias_mask] = parent2_linear.bias[bias_mask]

    new_net.last_input = None
    new_net.last_activations = None
    new_net.last_output_raw = None
    new_net.last_output_binary = None
    new_player.neural_net = new_net
    new_player.crossover_cut_points = cut_points
    return new_player

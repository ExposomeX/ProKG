import random

import torch


def graph_views(data, aug="random", aug_ratio=0.1):
    """
    Apply graph data augmentation.
    Args:
        data (Data): Original graph object.
        aug (str): One of 'dropN', 'permE', 'maskN', or 'random'.
        aug_ratio (float): Augmentation strength.
    Returns:
        Data: Augmented graph object.
    """
    device = data.x.device
    data = data.clone()

    data = data.cpu()

    if aug == "random":
        aug = random.choice(["dropN", "permE", "maskN"])

    if aug == "dropN":
        data = drop_nodes(data, aug_ratio)
    elif aug == "permE":
        data = permute_edges(data, aug_ratio)
    elif aug == "maskN":
        data = mask_nodes(data, aug_ratio)

    data = validate_data(data).to(device)
    return data


def drop_nodes(data, aug_ratio):
    """Apply node-drop augmentation."""
    node_num = data.x.size(0)
    if node_num == 0:
        return data

    keep_num = max(1, int(node_num * (1 - aug_ratio)))
    keep_idx = torch.randperm(node_num)[:keep_num].sort().values

    node_map = torch.full((node_num,), -1, dtype=torch.long)
    node_map[keep_idx] = torch.arange(len(keep_idx))

    if data.edge_index.size(1) > 0:
        row, col = data.edge_index
        mask = (node_map[row] != -1) & (node_map[col] != -1)
        data.edge_index = torch.stack([node_map[row[mask]], node_map[col[mask]]])
    else:
        data.edge_index = torch.empty((2, 0), dtype=torch.long)

    data.x = data.x[keep_idx]
    return data


def permute_edges(data, aug_ratio):
    """Apply edge-permutation augmentation."""
    edge_num = data.edge_index.size(1)
    if edge_num == 0:
        return data

    keep_num = max(1, int(edge_num * (1 - aug_ratio)))
    keep_idx = torch.randperm(edge_num)[:keep_num]

    data.edge_index = data.edge_index[:, keep_idx]
    return data


def mask_nodes(data, aug_ratio):
    """Apply node-feature masking."""
    node_num = data.x.size(0)
    if node_num == 0:
        return data

    mask_num = max(1, int(node_num * aug_ratio))
    mask_idx = torch.randperm(node_num)[:mask_num]

    data.x[mask_idx] = 0
    return data


def validate_data(data):
    """Validate graph integrity."""
    if data.edge_index.size(1) > 0:
        max_idx = data.edge_index.max()
        if max_idx >= data.x.size(0):
            raise ValueError(f"Edge index out of bounds: {max_idx} >= {data.x.size(0)}")
        if data.edge_index.min() < 0:
            raise ValueError("Negative edge index detected")
    return data

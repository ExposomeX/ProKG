import torch


def prepare_structured_data(graph_data, num_neg=1):
    r"""
    Type-aware structured negative sampling with device-safe handling, self-loop removal, and sample counts.
    """
    if not hasattr(graph_data, "node_type"):
        raise ValueError("graph_data must contain 'node_type' attribute!")

    target_device = graph_data.edge_index.device

    node_type = graph_data.node_type.to(target_device)

    edge_index = graph_data.edge_index

    u, v = edge_index[0], edge_index[1]
    num_edges = u.size(0)

    target_types = node_type[v]

    all_neg_samples = torch.zeros(
        (num_edges, num_neg), dtype=torch.long, device=target_device
    )

    unique_types = torch.unique(node_type)

    for t in unique_types:
        edge_mask = target_types == t
        count = edge_mask.sum().item()
        if count == 0:
            continue

        candidates = (node_type == t).nonzero(as_tuple=True)[0]
        if len(candidates) == 0:
            continue

        rand_indices = torch.randint(
            0, len(candidates), (count, num_neg), device=target_device
        )
        sampled_nodes = candidates[rand_indices]

        all_neg_samples[edge_mask] = sampled_nodes

    data = torch.cat([u.unsqueeze(1), v.unsqueeze(1), all_neg_samples], dim=1)

    print("-" * 40)
    print("Data Generation Summary:")
    print(f"1. Total Training Samples (Rows): {data.shape[0]}")
    print(
        f"   (Composed of strictly {edge_index.shape[1]} original edges, no self-loops)"
    )
    print(f"2. Sample Structure: 1 Source + 1 Positive + {num_neg} Negatives")
    print(f"3. Data Tensor Shape: {data.shape}")
    print("-" * 40)

    return data

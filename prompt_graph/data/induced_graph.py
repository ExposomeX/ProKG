import os
import pickle
import time
from collections import deque
from copy import deepcopy
from multiprocessing import set_start_method

import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, subgraph
from tqdm import tqdm

try:
    set_start_method("spawn", force=True)
except RuntimeError:
    pass


def to_device(tensor, device):
    if tensor.device != device:
        return tensor.to(device)
    return tensor


def load_edge_list(downstream_file_path):
    """
    Load edges and labels from a file.
    """
    edge_list = []
    labels = []
    with open(downstream_file_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                raise ValueError(
                    f"Invalid format in {downstream_file_path}: {line.strip()}"
                )
            src, tar, label = parts
            src, tar = int(src), int(tar)
            try:
                label = int(float(label))
            except ValueError:
                raise ValueError(f"Cannot convert label '{label}': {line.strip()}")
            edge_list.append((src, tar))
            labels.append(label)
    return edge_list, labels


class VirtualEdgeManager:
    def __init__(self, device):
        self.virtual_edges = {}
        self.device = device

    def add_edges(self, src, virtual_nodes):
        src = src.item() if isinstance(src, torch.Tensor) else src
        if src not in self.virtual_edges:
            self.virtual_edges[src] = []
        self.virtual_edges[src].extend(virtual_nodes)

    def get_virtual_neighbors(self, node):
        node = node.item() if isinstance(node, torch.Tensor) else node
        return self.virtual_edges.get(node, [])


def precompute_virtual_neighbors(
    data, degrees, K, device, target_nodes_set, batch_size=1024
):
    """
    Precompute virtual neighbors for low-degree target nodes in chunks to avoid OOM.
    """
    print(
        f"Precomputing virtual neighbors (target node pool: {len(target_nodes_set)})..."
    )
    start_time = time.time()

    virtual_neighbor_dict = {}
    features = data.x.to(device)
    labels = data.y.to(device)

    high_degree_mask = degrees > K
    high_degree_indices = high_degree_mask.nonzero(as_tuple=True)[0]

    target_nodes_tensor = torch.tensor(
        list(target_nodes_set), dtype=torch.long, device=device
    )
    target_degrees = degrees[target_nodes_tensor]
    low_degree_target_nodes = target_nodes_tensor[target_degrees <= K]

    if low_degree_target_nodes.size(0) == 0:
        print("No low-degree target nodes require virtual-neighbor computation.")
        return virtual_neighbor_dict

    unique_labels = torch.unique(labels)

    for label in unique_labels:
        current_label_low_mask = labels[low_degree_target_nodes] == label
        current_low_nodes = low_degree_target_nodes[current_label_low_mask]

        current_label_high_mask = labels[high_degree_indices] == label
        current_high_nodes = high_degree_indices[current_label_high_mask]

        M = current_low_nodes.size(0)
        N = current_high_nodes.size(0)

        if M == 0:
            continue

        actual_K = min(K, N)

        if actual_K > 0:
            low_feats = features[current_low_nodes]
            high_feats = features[current_high_nodes]

            topk_global_indices_list = []

            for i in range(0, M, batch_size):
                end_idx = min(i + batch_size, M)
                batch_low_feats = low_feats[i:end_idx]

                batch_distances = torch.cdist(batch_low_feats, high_feats, p=2.0)
                _, batch_topk_relative = torch.topk(
                    batch_distances, k=actual_K, dim=1, largest=False
                )

                batch_topk_global = current_high_nodes[batch_topk_relative]
                topk_global_indices_list.append(batch_topk_global.cpu())

                del batch_distances
                del batch_topk_relative
                if "cuda" in str(device):
                    torch.cuda.empty_cache()

            topk_global_indices = torch.cat(topk_global_indices_list, dim=0).tolist()
            current_low_nodes_cpu = current_low_nodes.cpu().tolist()

            for i, node_idx in enumerate(current_low_nodes_cpu):
                virtual_neighbor_dict[node_idx] = topk_global_indices[i]
        else:
            for node_idx in current_low_nodes.cpu().tolist():
                virtual_neighbor_dict[node_idx] = []

    print(
        f"Precomputation finished in {time.time() - start_time:.2f}s; cached {len(virtual_neighbor_dict)} required virtual nodes."
    )
    return virtual_neighbor_dict


def induced_graphs_from_file(
    data,
    downstream_file_path,
    dir_path,
    device="cpu",
    smallest_size=10,
    largest_size=30,
    K=3,
    file_identifier="",
):
    edge_list, labels = load_edge_list(downstream_file_path)
    total_edges = len(edge_list)
    induced_graph_list = []

    print(f"Processing {total_edges} edges to generate induced subgraphs...")

    degrees = torch.zeros(data.x.size(0), device=device)
    degrees.index_add_(
        0, data.edge_index[0], torch.ones(data.edge_index.size(1), device=device)
    )
    degrees.index_add_(
        0, data.edge_index[1], torch.ones(data.edge_index.size(1), device=device)
    )

    global_adj = {}
    edge_index_np = data.edge_index.cpu().numpy()
    for src, dst in edge_index_np.T:
        src, dst = int(src), int(dst)
        global_adj.setdefault(src, []).append(dst)

    v_edge_mgr = VirtualEdgeManager(device)

    target_nodes_set = set()
    for src, tar in edge_list:
        target_nodes_set.add(src)
        target_nodes_set.add(tar)

    precomputed_virtual_neighbors = precompute_virtual_neighbors(
        data, degrees, K, device, target_nodes_set, batch_size=1024
    )

    def get_combined_adj(node, subset):
        node = node.item() if isinstance(node, torch.Tensor) else node
        original = global_adj.get(node, [])
        virtual = v_edge_mgr.get_virtual_neighbors(node)
        return [n for n in original + virtual if n in subset]

    def hierarchical_truncate(center, subset, max_size):
        if not isinstance(center, torch.Tensor):
            center = torch.tensor(center, device=device)
        visited = {}
        queue = deque([(center, 0)])
        visited[center.item()] = 0
        nodes = []
        while queue and len(nodes) < max_size:
            node, dist = queue.popleft()
            nodes.append(node.item())
            if dist >= 3:
                continue
            neighbors = get_combined_adj(node, subset)
            for n in neighbors:
                n_tensor = torch.tensor(n, device=device)
                if n not in visited:
                    visited[n] = dist + 1
                    queue.append((n_tensor, dist + 1))
        sorted_nodes = sorted(
            visited.items(), key=lambda x: (x[1], -degrees[x[0]].item())
        )
        return [x[0] for x in sorted_nodes[:max_size]]

    def generate_subgraph(node_idx, degrees, current_hop, edge_index):
        node_degree = degrees[node_idx].item()
        virtual_nodes = []

        if node_degree > K:
            subset, _, _, _ = k_hop_subgraph(
                node_idx=node_idx, num_hops=current_hop, edge_index=edge_index
            )
        else:
            virtual_nodes = precomputed_virtual_neighbors.get(node_idx, [])
            initial_nodes = torch.tensor(
                [node_idx] + virtual_nodes, dtype=torch.long, device=device
            )
            subset, _, _, _ = k_hop_subgraph(
                node_idx=initial_nodes, num_hops=current_hop, edge_index=edge_index
            )

        while len(subset) < smallest_size // 2 and current_hop <= 2:
            current_hop += 1
            subset, _, _, _ = k_hop_subgraph(
                node_idx=[node_idx] + virtual_nodes,
                num_hops=current_hop,
                edge_index=edge_index,
            )

        return subset, virtual_nodes

    pbar = tqdm(
        total=total_edges,
        desc="Generating induced subgraphs",
        unit="edge",
        bar_format="{l_bar}{bar} | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    for index, ((src_n, tar_n), current_label) in enumerate(zip(edge_list, labels)):
        current_hop = 1

        if current_label == 1:
            mask = (data.edge_index[0] != src_n) | (data.edge_index[1] != tar_n)
            mask &= (data.edge_index[0] != tar_n) | (data.edge_index[1] != src_n)
            edge_index_temp = data.edge_index[:, mask].clone().to(device)
        else:
            edge_index_temp = data.edge_index.clone().to(device)

        edge_index_new = torch.cat(
            [
                edge_index_temp,
                torch.tensor(
                    [[src_n, src_n], [src_n, src_n]], dtype=torch.long, device=device
                ),
                torch.tensor(
                    [[tar_n, tar_n], [tar_n, tar_n]], dtype=torch.long, device=device
                ),
            ],
            dim=-1,
        )

        src_subset, src_virtual_nodes = generate_subgraph(
            src_n, degrees, current_hop, edge_index_new
        )
        tar_subset, tar_virtual_nodes = generate_subgraph(
            tar_n, degrees, current_hop, edge_index_new
        )

        for virtual_node in src_virtual_nodes:
            if virtual_node in src_subset:
                new_edge = torch.tensor(
                    [[src_n], [virtual_node]], dtype=torch.long, device=device
                )
                edge_index_new = torch.cat([edge_index_new, new_edge], dim=-1)
        for virtual_node in tar_virtual_nodes:
            if virtual_node in tar_subset:
                new_edge = torch.tensor(
                    [[tar_n], [virtual_node]], dtype=torch.long, device=device
                )
                edge_index_new = torch.cat([edge_index_new, new_edge], dim=-1)

        src_subset_edge_index, _ = subgraph(
            src_subset, edge_index_new, relabel_nodes=False
        )
        tar_subset_edge_index, _ = subgraph(
            tar_subset, edge_index_new, relabel_nodes=False
        )

        src_subset_x = data.x[src_subset]
        tar_subset_x = data.x[tar_subset]

        src_subset_graph = Data(x=src_subset_x, edge_index=src_subset_edge_index)
        tar_subset_graph = Data(x=tar_subset_x, edge_index=tar_subset_edge_index)

        if src_n in src_subset:
            src_mask = src_subset == src_n
            src_subset_graph.x[src_mask] *= 1.0
        if tar_n in tar_subset:
            tar_mask = tar_subset == tar_n
            tar_subset_graph.x[tar_mask] *= 1.0

        v_edge_mgr.add_edges(src_n, src_virtual_nodes)
        v_edge_mgr.add_edges(tar_n, tar_virtual_nodes)

        if len(src_subset) > largest_size // 2:
            src_keep = hierarchical_truncate(
                src_n, set(src_subset.cpu().numpy()), largest_size // 2
            )
            src_subset = torch.tensor(src_keep, device=device)
        if len(tar_subset) > largest_size // 2:
            tar_keep = hierarchical_truncate(
                tar_n, set(tar_subset.cpu().numpy()), largest_size // 2
            )
            tar_subset = torch.tensor(tar_keep, device=device)

        combined_subset = torch.unique(torch.cat([src_subset, tar_subset]))
        combined_edge_index, _ = subgraph(
            combined_subset, edge_index_new, relabel_nodes=True
        )
        combined_x = data.x[combined_subset]

        src_feature = data.x[src_n].clone().detach().unsqueeze(0)
        tar_feature = data.x[tar_n].clone().detach().unsqueeze(0)

        induced_graph = Data(
            x=combined_x,
            edge_index=combined_edge_index,
            y=torch.tensor(current_label),
            index=index,
            src_feature=src_feature,
            tar_feature=tar_feature,
            original_indices=combined_subset,
        ).to("cpu")

        induced_graph_list.append(deepcopy(induced_graph))

        pbar.update(1)
        pbar.set_postfix(
            {
                "src_nodes": len(src_subset),
                "tar_nodes": len(tar_subset),
                "total": len(combined_subset),
            }
        )

    pbar.close()

    os.makedirs(dir_path, exist_ok=True)
    file_name = (
        f"{file_identifier}_induced_graphs_edges_min{smallest_size}_max{largest_size}.pkl"
        if file_identifier
        else f"induced_graphs_edges_min{smallest_size}_max{largest_size}.pkl"
    )
    file_path_out = os.path.join(dir_path, file_name)
    with open(file_path_out, "wb") as f:
        pickle.dump(induced_graph_list, f)
    print(f"Induced subgraphs saved to: {file_path_out}")

    return induced_graph_list

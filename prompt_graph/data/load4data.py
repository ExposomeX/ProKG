import copy
import os
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from ogb.graphproppred import PygGraphPropPredDataset
from ogb.nodeproppred import PygNodePropPredDataset
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import train_test_split
from torch_geometric.data import Batch, Data
from torch_geometric.datasets import (
    Actor,
    Amazon,
    Flickr,
    Planetoid,
    Reddit,
    TUDataset,
    WebKB,
    WikiCS,
)
from torch_geometric.loader.cluster import ClusterData
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import to_undirected
from torch_geometric.utils import negative_sampling
from tqdm import tqdm

from ..defines import GRAPH_TASKS

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


def get_cluster_split(ids, features, train_ratio, val_ratio, seed, n_clusters):
    """Split node IDs by feature clusters without sharing clusters across splits."""
    ids = np.asarray(ids)
    features = np.asarray(features)
    if len(ids) != len(features):
        raise ValueError("IDs and features must contain the same number of rows")
    if len(ids) == 0:
        return [], [], []

    cluster_count = max(1, min(int(n_clusters), len(ids)))
    labels = KMeans(n_clusters=cluster_count, random_state=seed, n_init=10).fit_predict(
        features
    )
    clusters = [ids[labels == label].tolist() for label in np.unique(labels)]
    random.Random(seed).shuffle(clusters)

    target_sizes = {
        "train": max(0.0, train_ratio - val_ratio) * len(ids),
        "val": max(0.0, val_ratio) * len(ids),
        "test": max(0.0, 1.0 - train_ratio) * len(ids),
    }
    splits = {"train": [], "val": [], "test": []}
    for cluster in sorted(clusters, key=len, reverse=True):
        destination = max(
            target_sizes,
            key=lambda name: target_sizes[name] - len(splits[name]),
        )
        splits[destination].extend(cluster)

    return splits["train"], splits["val"], splits["test"]


def node_sample_and_save(data, k, folder, num_classes):
    labels = data.y.to("cpu")

    num_test = int(0.9 * data.num_nodes)
    if num_test < 1000:
        num_test = int(0.7 * data.num_nodes)
    test_idx = torch.randperm(data.num_nodes)[:num_test]
    test_labels = labels[test_idx]

    remaining_idx = torch.randperm(data.num_nodes)[num_test:]
    remaining_labels = labels[remaining_idx]

    train_idx = torch.cat(
        [remaining_idx[remaining_labels == i][:k] for i in range(num_classes)]
    )
    shuffled_indices = torch.randperm(train_idx.size(0))
    train_idx = train_idx[shuffled_indices]
    train_labels = labels[train_idx]

    torch.save(train_idx, os.path.join(folder, "train_idx.pt"))
    torch.save(train_labels, os.path.join(folder, "train_labels.pt"))
    torch.save(test_idx, os.path.join(folder, "test_idx.pt"))
    torch.save(test_labels, os.path.join(folder, "test_labels.pt"))


def edge_sample_and_save(
    file_path,
    folder,
    train_ratio=0.9,
    val_ratio=0.1,
    train_mode="Transductive",
    seed=42,
):
    """
    Build train, validation, and test splits from an edge file and save them.
    Semi-inductive modes support feature-cluster-based splitting.
    """

    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Reading file: {file_path}")
    data = pd.read_csv(
        file_path, sep=r"\s+", header=None, names=["node1", "node2", "label"]
    )

    assert train_ratio + val_ratio <= 1.0, (
        "The train and validation ratios must sum to at most 1"
    )

    data["dataset"] = "undefined"
    total_samples = len(data)

    biolink_data = None

    def get_biolink_features():
        nonlocal biolink_data
        if biolink_data is None:
            try:
                print("Loading BioLink features...")
                biolink_data, _, _ = load4node("BioLink")
            except ImportError:
                print(
                    "Warning: load4node not found. Using mock data structure if not defined."
                )
            except Exception as e:
                raise ValueError(f"Failed to load BioLink data: {e}")
        return biolink_data

    if train_mode == "Transductive":
        total_samples = len(data)
        n_train_fold = int(total_samples * train_ratio)
        n_val = int(n_train_fold * val_ratio / train_ratio)
        n_train = n_train_fold - n_val

        shuffled_indices = torch.randperm(len(data))
        data = data.iloc[shuffled_indices]

        train_fold = data[:n_train_fold]
        test_set = data[n_train_fold:]

        train_fold = train_fold.sample(frac=1, random_state=seed)
        train_set = train_fold[:n_train]
        val_set = train_fold[n_train:]

        data.iloc[:n_train_fold, data.columns.get_loc("dataset")] = "train_fold"
        data.iloc[n_train_fold:, data.columns.get_loc("dataset")] = "test"
        data.loc[data.index.isin(train_set.index), "dataset"] = "train"
        data.loc[data.index.isin(val_set.index), "dataset"] = "val"

    elif train_mode == "Semi-inductive-e":
        print("Mode: Semi-inductive-e (split by exposure/drug feature clusters)")

        unique_exposures = data["node1"].unique()

        b_data = get_biolink_features()

        valid_exposures = [pid for pid in unique_exposures if pid < len(b_data.x)]
        if len(valid_exposures) < len(unique_exposures):
            print(
                f"Warning: {len(unique_exposures) - len(valid_exposures)} exposure IDs are outside the feature index and will be ignored."
            )

        exposure_features = np.array(
            [
                b_data.x[pid].numpy() if torch.is_tensor(b_data.x) else b_data.x[pid]
                for pid in valid_exposures
            ]
        )

        train_drugs, val_drugs, test_drugs = get_cluster_split(
            ids=valid_exposures,
            features=exposure_features,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            n_clusters=100,
        )

        print(
            f"Cluster split - train drugs: {len(train_drugs)}, validation drugs: {len(val_drugs)}, test drugs: {len(test_drugs)}"
        )

        train_set = data[data["node1"].isin(train_drugs)]
        val_set = data[data["node1"].isin(val_drugs)]
        test_set = data[data["node1"].isin(test_drugs)]

        data.loc[data["node1"].isin(train_drugs), "dataset"] = "train"
        data.loc[data["node1"].isin(val_drugs), "dataset"] = "val"
        data.loc[data["node1"].isin(test_drugs), "dataset"] = "test"

    elif train_mode == "Semi-inductive-p":
        print("Mode: Semi-inductive-p (split by protein feature clusters)")

        unique_proteins = data["node2"].unique()

        b_data = get_biolink_features()
        valid_proteins = [pid for pid in unique_proteins if pid < len(b_data.x)]

        if len(valid_proteins) < len(unique_proteins):
            print(
                f"Warning: {len(unique_proteins) - len(valid_proteins)} protein IDs are outside the feature index."
            )

        protein_features = np.array(
            [
                b_data.x[pid].numpy() if torch.is_tensor(b_data.x) else b_data.x[pid]
                for pid in valid_proteins
            ]
        )

        train_prots, val_prots, test_prots = get_cluster_split(
            ids=valid_proteins,
            features=protein_features,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            n_clusters=50,
        )

        print(
            f"Cluster split - train proteins: {len(train_prots)}, validation proteins: {len(val_prots)}, test proteins: {len(test_prots)}"
        )

        train_set = data[data["node2"].isin(train_prots)]
        val_set = data[data["node2"].isin(val_prots)]
        test_set = data[data["node2"].isin(test_prots)]

        data.loc[data["node2"].isin(train_prots), "dataset"] = "train"
        data.loc[data["node2"].isin(val_prots), "dataset"] = "val"
        data.loc[data["node2"].isin(test_prots), "dataset"] = "test"

    elif train_mode == "Inductive":
        print("Mode: Inductive (two-sided random split)")
        drugs = data["node1"].unique()
        proteins = data["node2"].unique()
        np.random.shuffle(drugs)
        np.random.shuffle(proteins)

        n_drugs = len(drugs)
        n_train_drugs = int(n_drugs * train_ratio)
        train_drugs = drugs[:n_train_drugs]
        test_drugs = drugs[n_train_drugs:]

        n_proteins = len(proteins)
        n_train_proteins = int(n_proteins * train_ratio)
        train_proteins = proteins[:n_train_proteins]
        test_proteins = proteins[n_train_proteins:]

        train_fold = data[
            data["node1"].isin(train_drugs) & data["node2"].isin(train_proteins)
        ]
        test_set = data[
            data["node1"].isin(test_drugs) & data["node2"].isin(test_proteins)
        ]

        train_fold_drugs = train_fold["node1"].unique()
        train_fold_proteins = train_fold["node2"].unique()
        np.random.shuffle(train_fold_drugs)
        np.random.shuffle(train_fold_proteins)

        n_val_drugs = int(len(train_fold_drugs) * val_ratio / train_ratio)
        n_val_proteins = int(len(train_fold_proteins) * val_ratio / train_ratio)

        val_drugs = train_fold_drugs[:n_val_drugs]
        train_inner_drugs = train_fold_drugs[n_val_drugs:]

        val_proteins = train_fold_proteins[:n_val_proteins]
        train_inner_proteins = train_fold_proteins[n_val_proteins:]

        train_set = train_fold[
            train_fold["node1"].isin(train_inner_drugs)
            & train_fold["node2"].isin(train_inner_proteins)
        ]
        val_set = train_fold[
            train_fold["node1"].isin(val_drugs) & train_fold["node2"].isin(val_proteins)
        ]

        data.loc[train_set.index, "dataset"] = "train"
        data.loc[val_set.index, "dataset"] = "val"
        data.loc[test_set.index, "dataset"] = "test"

    else:
        raise ValueError(
            "train_mode must be one of: 'Transductive', 'Semi-inductive-e', 'Semi-inductive-p', 'Inductive'"
        )

    train_set = data[data["dataset"] == "train"]
    val_set = data[data["dataset"] == "val"]
    test_set = data[data["dataset"] == "test"]

    undefined_rows = data[data["dataset"] == "undefined"]
    if len(undefined_rows) > 0:
        print(
            f"Found {len(undefined_rows)} unassigned rows, possibly from missing features or inductive split boundaries; saving separately"
        )
        undefined_file_name = f"{os.path.splitext(os.path.basename(file_path))[0]}_{train_mode}_undefined.txt"
        undefined_rows[["node1", "node2", "label", "dataset"]].to_csv(
            os.path.join(folder, undefined_file_name),
            sep=" ",
            index=False,
            header=False,
        )

    def process_subset(subset):
        return (torch.tensor(subset.index.values), torch.tensor(subset["label"].values))

    train_idx, train_labels = process_subset(train_set)
    val_idx, val_labels = process_subset(val_set)
    test_idx, test_labels = process_subset(test_set)

    os.makedirs(folder, exist_ok=True)

    torch.save(train_idx, os.path.join(folder, "train_idx.pt"))
    torch.save(train_labels, os.path.join(folder, "train_labels.pt"))
    torch.save(val_idx, os.path.join(folder, "val_idx.pt"))
    torch.save(val_labels, os.path.join(folder, "val_labels.pt"))
    torch.save(test_idx, os.path.join(folder, "test_idx.pt"))
    torch.save(test_labels, os.path.join(folder, "test_labels.pt"))

    base_name = os.path.basename(file_path)
    new_file_name = f"{os.path.splitext(base_name)[0]}_{train_mode}.txt"
    data[["node1", "node2", "label", "dataset"]].to_csv(
        os.path.join(folder, new_file_name), sep=" ", index=False, header=False
    )

    train_val_overlap = len(set(train_set.index) & set(val_set.index))
    train_test_overlap = len(set(train_set.index) & set(test_set.index))
    val_test_overlap = len(set(val_set.index) & set(test_set.index))

    print(
        f"Split complete | train: {len(train_set)} | validation: {len(val_set)} | test: {len(test_set)}"
    )
    print(
        f"Overlap check: train-validation: {train_val_overlap}, train-test: {train_test_overlap}, validation-test: {val_test_overlap}"
    )

    if abs(len(train_set) / total_samples - (train_ratio - val_ratio)) > 0.05:
        print(
            "Note: cluster-based splitting may shift the training ratio from its configured value"
        )

    assert train_val_overlap == 0, "Training and validation sets overlap"
    assert train_test_overlap == 0, "Training and test sets overlap"
    assert val_test_overlap == 0, "Validation and test sets overlap"


def edge_sample_and_save_by_k(
    file_path, k, folder, num_classes, test_ratio=0.8, seed=42
):
    """
    Build a k-shot training set, split validation and test data, and save dataset labels.

    Args:
    - file_path: Path to the edge data file.
    - k: Number of training samples per class.
    - folder: Output directory.
    - num_classes: Total number of classes, usually two.
    - test_ratio: Test-set ratio; defaults to 0.8.
    """

    data = pd.read_csv(
        file_path, sep=r"\s+", header=None, names=["node1", "node2", "label"]
    )

    data["dataset"] = "undefined"

    assert len(data) > num_classes * k, f"Insufficient data for {k} samples per class"

    labels = torch.tensor(data["label"].values, dtype=torch.long)
    indices = torch.arange(len(data))

    train_val_idx, test_idx = train_test_split(
        indices.numpy(),
        test_size=test_ratio,
        stratify=labels.numpy(),
        random_state=seed,
    )
    train_val_idx = torch.tensor(train_val_idx)
    test_idx = torch.tensor(test_idx)

    assert len(train_val_idx) >= num_classes * k, (
        f"The remaining data ({len(train_val_idx)}) cannot provide {num_classes * k} training samples"
    )

    train_mask = torch.zeros(len(train_val_idx), dtype=torch.bool)
    train_val_labels = labels[train_val_idx]

    for cls in range(num_classes):
        cls_indices = torch.where(train_val_labels == cls)[0]
        if len(cls_indices) < k:
            raise ValueError(
                f"Class {cls} has {len(cls_indices)} remaining samples, fewer than the required {k}"
            )
        selected = cls_indices[torch.randperm(len(cls_indices))[:k]]
        train_mask[selected] = True

    train_idx = train_val_idx[train_mask]

    val_idx = train_val_idx[~train_mask]

    assert len(val_idx) > 0, "The validation set is empty; check the data size and k"

    data.loc[data.index[train_idx.numpy()], "dataset"] = "train"
    data.loc[data.index[val_idx.numpy()], "dataset"] = "val"
    data.loc[data.index[test_idx.numpy()], "dataset"] = "test"

    os.makedirs(folder, exist_ok=True)
    torch.save(train_idx, os.path.join(folder, "train_idx.pt"))
    torch.save(labels[train_idx], os.path.join(folder, "train_labels.pt"))
    torch.save(val_idx, os.path.join(folder, "val_idx.pt"))
    torch.save(labels[val_idx], os.path.join(folder, "val_labels.pt"))
    torch.save(test_idx, os.path.join(folder, "test_idx.pt"))
    torch.save(labels[test_idx], os.path.join(folder, "test_labels.pt"))

    base_name = os.path.basename(file_path)
    new_file_name = f"{os.path.splitext(base_name)[0]}_kshot.txt"
    data[["node1", "node2", "label", "dataset"]].to_csv(
        os.path.join(folder, new_file_name), sep=" ", index=False, header=False
    )

    print(
        f"Data saved | train: {len(train_idx)} | validation: {len(val_idx)} | test: {len(test_idx)}"
    )
    print(f"Saved file with dataset labels: {new_file_name}")


def node_degree_as_features(data_list):
    from torch_geometric.utils import degree

    for data in data_list:
        deg = degree(data.edge_index[0], dtype=torch.long)

        deg = deg.view(-1, 1).float()

        if data.x is None:
            data.x = deg
        else:
            data.x = torch.cat([data.x, deg], dim=1)


def load4node(dataname, dataclean=0):
    print(dataname)
    if dataname in ["PubMed", "CiteSeer", "Cora"]:
        dataset = Planetoid(
            root="data/Planetoid", name=dataname, transform=NormalizeFeatures()
        )
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname in ["Computers", "Photo"]:
        dataset = Amazon(root="data/amazon", name=dataname)
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == "Reddit":
        dataset = Reddit(root="data/Reddit")
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == "WikiCS":
        dataset = WikiCS(root="data/WikiCS")
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == "Flickr":
        dataset = Flickr(root="data/Flickr")
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname in ["Wisconsin", "Texas"]:
        dataset = WebKB(root="data/" + dataname, name=dataname)
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == "Actor":
        dataset = Actor(root="data/Actor")
        data = dataset[0]
        input_dim = dataset.num_features
        out_dim = dataset.num_classes
    elif dataname == "ogbn-arxiv":
        dataset = PygNodePropPredDataset(name="ogbn-arxiv", root="data")
        data = dataset[0]
        input_dim = data.x.shape[1]
        out_dim = dataset.num_classes
    elif dataname in ["ENZYMES", "PROTEINS"]:
        dataset = TUDataset(root="data/TUDataset", name=dataname, use_node_attr=True)
        node_class = dataset.data.x[:, -3:]
        input_dim = dataset.num_node_features
        out_dim = dataset.num_node_labels
        data = Batch.from_data_list(dataset)
        data.y = node_class.nonzero().T[1]
    elif dataname == "BioLink":
        processed_path = "data/BioLink/processed"
        os.makedirs(processed_path, exist_ok=True)
        data_path = os.path.join(processed_path, "data.pt")

        if os.path.exists(data_path):
            data = torch.load(data_path)
            input_dim = data.x.size(1)
            out_dim = len(torch.unique(data.y))
        else:
            raw_path = "data/BioLink/raw"
            data, input_dim, out_dim = load_custom_dataset(raw_path, dataclean)
            torch.save(data, data_path)

        print(
            f"BioLink data loaded. Input Dimension: {input_dim}, Output Dimension: {out_dim}"
        )
    else:
        raise ValueError(f"Unsupported NodeTask on dataset: {dataname}.")
    return data, input_dim, out_dim

def load4link_prediction_single_graph(dataname, num_per_samples=1):
    data, input_dim, output_dim = load4node(dataname)

    
    r"""Perform negative sampling to generate negative neighbor samples"""
    if data.is_directed():
        row, col = data.edge_index
        row, col = torch.cat([row, col], dim=0), torch.cat([col, row], dim=0)
        edge_index = torch.stack([row, col], dim=0)
    else:
        edge_index = data.edge_index
    neg_edge_index = negative_sampling(
        edge_index=edge_index,
        num_nodes=data.num_nodes,
        num_neg_samples=data.num_edges * num_per_samples,
    )

    edge_index = torch.cat([data.edge_index, neg_edge_index], dim=-1)
    edge_label = torch.cat([torch.ones(data.num_edges), torch.zeros(neg_edge_index.size(1))], dim=0)

    return data, edge_label, edge_index, input_dim, output_dim

def load_custom_dataset(path, dataclean=0):
    mapping_file = os.path.join(path, "BioLink_mapping.txt")
    edges_file = os.path.join(path, "BioLink_edges.tsv")
    features_file = os.path.join(path, "BioLink_feature.txt")

    node_index_to_encoding = {}
    type_to_label = {}
    labels = []
    current_label = 0

    with open(mapping_file, "r") as f:
        next(f)
        for line in f:
            node_index, encoding, node_type, id = line.strip().split("\t")
            node_index_to_encoding[node_index] = int(encoding)

            if node_type not in type_to_label:
                type_to_label[node_type] = current_label
                current_label += 1

            labels.append(type_to_label[node_type])

    labels = torch.tensor(labels, dtype=torch.long)

    edge_index = []
    with open(edges_file, "r") as f:
        next(f)
        for line in f:
            src, dst = line.strip().split("\t")[:2]
            src_encoding = node_index_to_encoding.get(src)
            dst_encoding = node_index_to_encoding.get(dst)
            if src_encoding is None or dst_encoding is None:
                raise ValueError(
                    f"Node {src} or {dst} from the edge file is missing from the mapping file"
                )
            edge_index.append([src_encoding, dst_encoding])
            edge_index.append([dst_encoding, src_encoding])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

    if dataclean == 1:
        downstream_file = "data/BioLink/downstream/EPInet_sample.txt"
        edges_to_remove = set()
        with open(downstream_file, "r") as f:
            for line in f:
                src, dst, flag = map(int, line.strip().split())
                if flag == 1:
                    edges_to_remove.add((src, dst))
                    edges_to_remove.add((dst, src))

        mask = torch.ones(edge_index.size(1), dtype=torch.bool)
        for i, (src, dst) in enumerate(edge_index.t().tolist()):
            if (src, dst) in edges_to_remove:
                mask[i] = False
        edge_index = edge_index[:, mask]

    features = torch.tensor(
        [
            [float(value) for value in line.strip().split()]
            for line in open(features_file, "r")
        ],
        dtype=torch.float,
    )

    if features.size(0) != len(labels):
        print("--- Dimension check failed ---")
        print(f"Feature matrix rows (features.size(0)): {features.size(0)}")
        print(f"Label count (len(labels)): {len(labels)}")

        raise ValueError(
            f"Node count ({len(labels)}) does not match feature count ({features.size(0)}); check the data files"
        )

    data = Data(x=features, edge_index=edge_index, y=labels)

    input_dim = features.size(1)
    out_dim = len(type_to_label)
    return data, input_dim, out_dim

def NodePretrain(data, num_parts=200, split_method="Random Walk"):
    mapping_file_path = "./data/BioLink/raw/BioLink_mapping.txt"

    if split_method == "Cluster":
        x = data.x.detach()
        edge_index = data.edge_index
        edge_index = to_undirected(edge_index)

        n_id = torch.arange(data.num_nodes)

        node_type = torch.zeros(data.num_nodes, dtype=torch.long)

        type_map = {"exposure": 0, "protein": 1, "disease": 2, "go": 3}

        if os.path.exists(mapping_file_path):
            print(f"NodePretrain: Loading node types from {mapping_file_path}...")
            with open(mapping_file_path, "r") as f:
                first_line = f.readline().strip().split()

                if first_line[0].isdigit():
                    nid = int(first_line[1])
                    ntype_str = first_line[2]
                    if ntype_str in type_map:
                        node_type[nid] = type_map[ntype_str]

                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        nid = int(parts[1])
                        ntype_str = parts[2]
                        if ntype_str in type_map:
                            node_type[nid] = type_map[ntype_str]
            print("NodePretrain: Node types loaded successfully.")
        else:
            print(
                f"Warning: Mapping file not found at {mapping_file_path}. node_type will be all zeros."
            )

        data = Data(x=x, edge_index=edge_index, n_id=n_id, node_type=node_type)

        graph_list = list(ClusterData(data=data, num_parts=num_parts))
    elif split_method == "Random Walk":
        from torch_cluster import random_walk

        split_ratio = 0.1
        walk_length = 30
        all_random_node_list = torch.randperm(data.num_nodes)
        selected_node_num_for_random_walk = int(split_ratio * data.num_nodes)
        random_node_list = all_random_node_list[:selected_node_num_for_random_walk]
        walk_list = random_walk(
            data.edge_index[0],
            data.edge_index[1],
            random_node_list,
            walk_length=walk_length,
        )

        graph_list = []
        skip_num = 0
        for walk in walk_list:
            subgraph_nodes = torch.unique(walk)
            if len(subgraph_nodes) < 5:
                skip_num += 1
                continue
            subgraph_data = data.subgraph(subgraph_nodes)

            graph_list.append(subgraph_data)

        print(
            f"Total {len(graph_list)} random walk subgraphs with nodes more than 5, and there are {skip_num} skipped subgraphs with nodes less than 5."
        )

    else:
        print("None split method!")
        exit()

    return graph_list


def generate_EPInet_dataset(
    data_root="data/BioLink",
    output_file="EPInet_sample.txt",
    input_csv="EPInet_input.csv",
    negative_ratio=1.0,
    sample_size=1000,
    overwrite_data=True,
    negative_mode="random",
    mode="selftrain",
    difficulty=1,
    hard_per_iter=8000,
    max_iters=15,
    diversity_alpha=0.25,
    phi=0.4,
    psi=0.5,
    percentile_threshold=0.9,
    path_threshold=3,
    degree_threshold=5,
    distance_lower_bound=5,
):
    """Generate a downstream dataset with configurable intelligent negative sampling."""

    downstream_dir = Path(data_root) / "downstream"
    raw_dir = Path(data_root) / "raw"
    processed_dir = Path(data_root) / "processed"
    downstream_dir.mkdir(parents=True, exist_ok=True)

    data, _, _ = load4node("BioLink")

    mapping_file = raw_dir / "BioLink_mapping.txt"
    feature_file = downstream_dir / "input_feature.txt"
    output_file = downstream_dir / output_file

    features = pd.read_csv(feature_file, sep=",", header=0)
    features.columns = ["id"] + [f"f_{i}" for i in range(len(features.columns) - 1)]

    node_info = {}
    max_encoding = -1
    max_node_index_num = -1

    with open(mapping_file, "r") as f:
        next(f)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                node_index_str = parts[0]
                encoding = int(parts[1])
                node_type = parts[2]
                composite_node_id = parts[3]

                index_num = int("".join(filter(str.isdigit, node_index_str)))
                max_node_index_num = max(max_node_index_num, index_num)

                node_id_parts = composite_node_id.split("^")
                unique_parts = []
                seen = set()
                for part in node_id_parts:
                    if part.strip() and part not in seen:
                        seen.add(part)
                        unique_parts.append(part)

                for part in unique_parts:
                    if part in node_info:
                        pass

                    node_info[part] = (node_index_str, encoding, node_type)

                max_encoding = max(max_encoding, encoding)

    def precompute_network_metrics():
        """Build a graph that retains all nodes."""
        degree_dict = defaultdict(int)
        all_nodes = set()

        for src, dst in data.edge_index.t().tolist():
            degree_dict[src] += 1
            degree_dict[dst] += 1
            all_nodes.add(src)
            all_nodes.add(dst)

        G = nx.Graph()
        G.add_nodes_from(all_nodes)
        G.add_edges_from(data.edge_index.t().tolist())

        return degree_dict, G

    degree_dict, G = precompute_network_metrics()
    feature_matrix = data.x.numpy()

    def generate_hard_negatives(
        pos_edges,
        edge_set,
        feature_matrix,
        required_num: int = 20000,
        neg_edges=None,
        mode="selftrain",
        hard_per_iter: int = 10000,
        max_iters: int = 20,
        diversity_alpha: float = 0.25,
        ema_decay: float = 0.999,
        temperature: float = 3.0,
        max_score_threshold: float = 0.51,
        path_threshold: int = 7,
        difficulty=1,
        seed: int = 42,
        sim_topk_per_pos=100,
        mix_ratios=None,
    ):
        """
        Generate hard negative samples with optional mixing with random negatives.

        Args:
            mix_ratios (float or None): If provided (0 < mix_ratios < 1),
                the final negatives will be a mix of `mix_ratios * required_num` from the main mode
                and `(1 - mix_ratios) * required_num` from random sampling.
                Ensures no duplicates and respects total count.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(
            f"[Ultimate Negative Sampler v10.0] Mode: {mode.upper()} | Device: {device}"
        )
        if mix_ratios is not None:
            print(f"  → Mix enabled: hard ratio = {mix_ratios:.2f}")

        if isinstance(feature_matrix, np.ndarray):
            feature_matrix = torch.from_numpy(feature_matrix).float()
        feature_matrix = feature_matrix.to(device)

        all_drugs = sorted({d for d, _ in pos_edges})
        all_prots = sorted({p for _, p in pos_edges})
        drug2idx = {d: i for i, d in enumerate(all_drugs)}
        prot2idx = {p: i for i, p in enumerate(all_prots)}
        n_drug = len(all_drugs)
        n_prot = len(all_prots)

        drug_emb = feature_matrix[[drug2idx[d] for d in all_drugs]].to(device)
        prot_emb = feature_matrix[[prot2idx[p] + n_drug for p in all_prots]].to(device)

        forbidden = {(d, p) for d, p in edge_set}

        if neg_edges is not None:
            candidate_pool = [(d, p) for d, p in neg_edges if (d, p) not in forbidden]
        else:
            candidate_pool = [
                (d, p) for d in all_drugs for p in all_prots if (d, p) not in forbidden
            ]

        if len(candidate_pool) == 0:
            raise ValueError("The candidate pool is empty")

        print(f"Negative candidate pool size: {len(candidate_pool):,}")

        def _sample_random_negatives(num: int, exclude_set: set) -> List[Tuple]:
            available = [pair for pair in candidate_pool if pair not in exclude_set]
            if len(available) < num:
                print(
                    f"[Warning] Only {len(available)} random candidates available, need {num}"
                )
                selected = available
            else:
                selected = random.sample(available, num)
            return [(d, p, 0.0) for d, p in selected]

        if mode == "random":
            print(f"[Mode: RANDOM] Sampling {required_num} random negatives")
            indices = torch.randperm(len(candidate_pool))[:required_num]
            final_negs = [
                (candidate_pool[i][0], candidate_pool[i][1], 0.0) for i in indices
            ]
            print("Random negative generation complete")
            return final_negs

        elif mode == "path":
            print(
                f"[Mode: PATH] Structural negatives with shortest path > {path_threshold}"
            )

            G = nx.Graph()
            G.add_nodes_from(all_drugs, bipartite=0)
            G.add_nodes_from(all_prots, bipartite=1)
            G.add_edges_from(pos_edges)

            neg_samples = []
            sampled_set = set()
            attempts = 0
            max_attempts = required_num * 20

            candidate_list = list(candidate_pool)

            while len(neg_samples) < required_num and attempts < max_attempts:
                if not candidate_list:
                    break

                d, p = random.choice(candidate_list)

                if (d, p) in sampled_set:
                    attempts += 1
                    continue

                try:
                    path_len = nx.shortest_path_length(G, d, p)
                    if path_len > path_threshold:
                        neg_samples.append((d, p, 0.0))
                        sampled_set.add((d, p))
                except (nx.NodeNotFound, nx.NetworkXNoPath):
                    neg_samples.append((d, p, 0.0))
                    sampled_set.add((d, p))

                attempts += 1

            hard_negs = neg_samples[:required_num]

        elif mode == "selftrain":
            print("[Mode: SELFTRAIN]")

            id2pair = {i: pair for i, pair in enumerate(candidate_pool)}
            n_cand = len(candidate_pool)

            class Scorer(nn.Module):
                def __init__(self, dim):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(dim * 4, dim),
                        nn.ReLU(),
                        nn.LayerNorm(dim),
                        nn.Linear(dim, dim),
                        nn.ReLU(),
                        nn.LayerNorm(dim),
                        nn.Linear(dim, 1),
                    )
                    for m in self.net:
                        if isinstance(m, nn.Linear):
                            nn.init.xavier_uniform_(m.weight)

                def forward(self, d_emb, p_emb):
                    x = torch.cat(
                        [d_emb, p_emb, d_emb * p_emb, (d_emb - p_emb).abs()], dim=-1
                    )
                    return self.net(x).squeeze(-1)

            student = Scorer(drug_emb.size(1)).to(device)
            teacher = copy.deepcopy(student)
            for p in teacher.parameters():
                p.requires_grad = False

            optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)

            current_neg_buffer = []
            keep_ratio = 0.6
            easy_threshold = 0.4
            drug_count = torch.zeros(n_drug, device=device)
            prot_count = torch.zeros(n_prot, device=device)

            for it in range(1, max_iters + 1):
                student.train()

                for _ in range(50):
                    optimizer.zero_grad()

                    d_idx = torch.tensor(
                        [drug2idx[d] for d, _ in pos_edges], device=device
                    )
                    p_idx = torch.tensor(
                        [prot2idx[p] for _, p in pos_edges], device=device
                    )
                    pos_score = student(drug_emb[d_idx], prot_emb[p_idx])
                    pos_loss = F.binary_cross_entropy_with_logits(
                        pos_score, torch.ones_like(pos_score)
                    )

                    if len(current_neg_buffer) > 0:
                        batch = random.sample(
                            current_neg_buffer, min(8192, len(current_neg_buffer))
                        )
                        nd_idx = torch.tensor(
                            [drug2idx[d] for d, p, _, _ in batch], device=device
                        )
                        np_idx = torch.tensor(
                            [prot2idx[p] for d, p, _, _ in batch], device=device
                        )
                        labels = torch.tensor(
                            [lbl for _, _, lbl, _ in batch], device=device
                        )
                        neg_score = student(drug_emb[nd_idx], prot_emb[np_idx])
                        neg_loss = F.binary_cross_entropy_with_logits(neg_score, labels)
                    else:
                        num_neg = len(pos_edges) * 1
                        selected = (
                            candidate_pool
                            if len(candidate_pool) <= num_neg
                            else random.sample(candidate_pool, num_neg)
                        )
                        nd_idx = torch.tensor(
                            [drug2idx[d] for d, p in selected], device=device
                        )
                        np_idx = torch.tensor(
                            [prot2idx[p] for d, p in selected], device=device
                        )
                        neg_score = student(drug_emb[nd_idx], prot_emb[np_idx])
                        neg_loss = F.binary_cross_entropy_with_logits(
                            neg_score, torch.zeros_like(neg_score)
                        )

                    loss = pos_loss + neg_loss
                    loss.backward()
                    optimizer.step()

                with torch.no_grad():
                    for p_t, p_s in zip(teacher.parameters(), student.parameters()):
                        p_t.data = ema_decay * p_t.data + (1.0 - ema_decay) * p_s.data

                teacher.eval()
                with torch.no_grad():
                    d_idx_pos = torch.tensor(
                        [drug2idx[d] for d, _ in pos_edges], device=device
                    )
                    p_idx_pos = torch.tensor(
                        [prot2idx[p] for _, p in pos_edges], device=device
                    )
                    pos_logits = teacher(drug_emb[d_idx_pos], prot_emb[p_idx_pos])
                    pos_probs = torch.sigmoid(pos_logits / temperature)
                    tau = torch.median(pos_probs) - 0.01
                    tau = torch.clamp(tau, min=0.1, max=0.5)

                teacher.eval()
                with torch.no_grad():
                    scores_list = []
                    for i in range(0, n_cand, 16384):
                        batch_pairs = candidate_pool[i : i + 16384]
                        d_batch = torch.tensor(
                            [drug2idx[d] for d, p in batch_pairs], device=device
                        )
                        p_batch = torch.tensor(
                            [prot2idx[p] for d, p in batch_pairs], device=device
                        )
                        logits = teacher(drug_emb[d_batch], prot_emb[p_batch])
                        prob = torch.sigmoid(logits / temperature)
                        scores_list.append(prob)
                    scores = torch.cat(scores_list)

                drug_ids = torch.tensor(
                    [drug2idx[id2pair[i][0]] for i in range(n_cand)], device=device
                )
                prot_ids = torch.tensor(
                    [prot2idx[id2pair[i][1]] for i in range(n_cand)], device=device
                )
                penalty = diversity_alpha * (
                    torch.log1p(drug_count[drug_ids])
                    + torch.log1p(prot_count[prot_ids])
                )
                final_scores = scores - penalty

                final_scores = torch.where(
                    scores > tau, final_scores - 99999.0, final_scores
                )

                topk = min(hard_per_iter, len(final_scores))
                top_indices = torch.topk(final_scores, k=topk).indices

                new_candidates = []
                for idx in top_indices:
                    if scores[idx] > tau:
                        continue
                    i = idx.item()
                    d, p = id2pair[i]
                    score = scores[idx].item()
                    new_candidates.append((d, p, score, score))

                current_neg_buffer = [
                    x for x in current_neg_buffer if x[3] >= easy_threshold
                ]
                if len(current_neg_buffer) > 0:
                    current_neg_buffer.sort(key=lambda x: x[3], reverse=True)
                    keep_num = max(1, int(len(current_neg_buffer) * keep_ratio))
                    current_neg_buffer = current_neg_buffer[:keep_num]

                current_neg_buffer.extend(new_candidates)
                seen = set()
                dedup = []
                for item in current_neg_buffer:
                    key = (item[0], item[1])
                    if key not in seen:
                        seen.add(key)
                        dedup.append(item)
                current_neg_buffer = dedup

                for d, p, _, s in new_candidates:
                    drug_count[drug2idx[d]] += 1
                    prot_count[prot2idx[p]] += 1

                avg_score = (
                    np.mean([s for _, _, _, s in current_neg_buffer])
                    if current_neg_buffer
                    else 0.0
                )
                print(
                    f"Iter {it:02d} | Buffer: {len(current_neg_buffer):6d} | "
                    f"New: +{len(new_candidates):4d} | Avg difficulty: {avg_score:.4f}"
                )

            current_neg_buffer.sort(key=lambda x: x[3], reverse=True)
            hard_negs = [
                (d, p, 0.0) for d, p, _, _ in current_neg_buffer[:required_num]
            ]
            final_avg = np.mean([s for _, _, _, s in current_neg_buffer[:required_num]])
            print(
                f"[SELFTRAIN_EVO] Evolution complete: generated {len(hard_negs)} negatives with average difficulty {final_avg:.4f}"
            )

        elif mode == "gradient":
            print("[Mode: GRADIENT_EVO] Evolutionary gradient guidance")

            id2pair = {i: pair for i, pair in enumerate(candidate_pool)}
            n_cand = len(candidate_pool)

            class Scorer(nn.Module):
                def __init__(self, dim):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(dim * 4, dim),
                        nn.ReLU(),
                        nn.LayerNorm(dim),
                        nn.Linear(dim, dim),
                        nn.ReLU(),
                        nn.LayerNorm(dim),
                        nn.Linear(dim, 1),
                    )
                    for m in self.net:
                        if isinstance(m, nn.Linear):
                            nn.init.xavier_uniform_(m.weight)

                def forward(self, d_emb, p_emb):
                    x = torch.cat(
                        [d_emb, p_emb, d_emb * p_emb, (d_emb - p_emb).abs()], dim=-1
                    )
                    return self.net(x).squeeze(-1)

            student = Scorer(drug_emb.size(1)).to(device)
            teacher = copy.deepcopy(student)
            for p in teacher.parameters():
                p.requires_grad = False

            optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)

            evo_buffer = []
            max_buffer_size = required_num * 2
            drug_count = torch.zeros(n_drug, device=device)
            prot_count = torch.zeros(n_prot, device=device)
            min_grad_contrib = 1e-4

            for it in range(1, max_iters + 1):
                student.train()

                for _ in range(30):
                    optimizer.zero_grad()

                    d_idx = torch.tensor(
                        [drug2idx[d] for d, _ in pos_edges], device=device
                    )
                    p_idx = torch.tensor(
                        [prot2idx[p] for _, p in pos_edges], device=device
                    )
                    pos_score = student(drug_emb[d_idx], prot_emb[p_idx])
                    pos_loss = F.binary_cross_entropy_with_logits(
                        pos_score, torch.ones_like(pos_score)
                    )

                    if len(evo_buffer) > 0:
                        batch = random.sample(evo_buffer, min(8192, len(evo_buffer)))
                        nd_idx = torch.tensor(
                            [drug2idx[d] for d, p, _, _ in batch], device=device
                        )
                        np_idx = torch.tensor(
                            [prot2idx[p] for d, p, _, _ in batch], device=device
                        )
                        labels = torch.tensor(
                            [lbl for _, _, lbl, _ in batch], device=device
                        )
                        neg_score = student(drug_emb[nd_idx], prot_emb[np_idx])
                        neg_loss = F.binary_cross_entropy_with_logits(neg_score, labels)
                    else:
                        num_neg = len(pos_edges) * 4
                        selected = (
                            candidate_pool
                            if len(candidate_pool) <= num_neg
                            else random.sample(candidate_pool, num_neg)
                        )
                        nd_idx = torch.tensor(
                            [drug2idx[d] for d, p in selected], device=device
                        )
                        np_idx = torch.tensor(
                            [prot2idx[p] for d, p in selected], device=device
                        )
                        neg_score = student(drug_emb[nd_idx], prot_emb[np_idx])
                        neg_loss = F.binary_cross_entropy_with_logits(
                            neg_score, torch.zeros_like(neg_score)
                        )

                    loss = pos_loss + neg_loss
                    loss.backward()
                    optimizer.step()

                with torch.no_grad():
                    for p_t, p_s in zip(teacher.parameters(), student.parameters()):
                        p_t.data = ema_decay * p_t.data + (1.0 - ema_decay) * p_s.data

                teacher.eval()
                with torch.no_grad():
                    d_idx_pos = torch.tensor(
                        [drug2idx[d] for d, _ in pos_edges], device=device
                    )
                    p_idx_pos = torch.tensor(
                        [prot2idx[p] for _, p in pos_edges], device=device
                    )
                    pos_logits = teacher(drug_emb[d_idx_pos], prot_emb[p_idx_pos])
                    pos_probs = torch.sigmoid(pos_logits / temperature)
                    tau = torch.median(pos_probs) - 0.01
                    tau = torch.clamp(tau, min=0.1, max=0.5)

                teacher.eval()
                with torch.no_grad():
                    scores_list = []
                    for i in range(0, n_cand, 16384):
                        batch_pairs = candidate_pool[i : i + 16384]
                        d_batch = torch.tensor(
                            [drug2idx[d] for d, p in batch_pairs], device=device
                        )
                        p_batch = torch.tensor(
                            [prot2idx[p] for d, p in batch_pairs], device=device
                        )
                        logits = teacher(drug_emb[d_batch], prot_emb[p_batch])
                        prob = torch.sigmoid(logits / temperature)
                        scores_list.append(prob)
                    scores = torch.cat(scores_list)

                drug_ids = torch.tensor(
                    [drug2idx[id2pair[i][0]] for i in range(n_cand)], device=device
                )
                prot_ids = torch.tensor(
                    [prot2idx[id2pair[i][1]] for i in range(n_cand)], device=device
                )
                penalty = diversity_alpha * (
                    torch.log1p(drug_count[drug_ids])
                    + torch.log1p(prot_count[prot_ids])
                )
                final_scores = scores - penalty
                final_scores = torch.where(
                    scores > tau, final_scores - 99999.0, final_scores
                )

                topk = min(hard_per_iter, len(final_scores))
                top_indices = torch.topk(final_scores, k=topk).indices

                new_candidates = []
                student.eval()
                for idx in top_indices:
                    if scores[idx] > tau:
                        continue
                    i = idx.item()
                    d, p = id2pair[i]
                    soft_label = scores[idx].item()

                    d_e = drug_emb[drug2idx[d]].detach().clone().requires_grad_(True)
                    p_e = prot_emb[prot2idx[p]].detach().clone().requires_grad_(True)
                    score = student(d_e.unsqueeze(0), p_e.unsqueeze(0))
                    neg_loss = F.binary_cross_entropy_with_logits(
                        score, torch.tensor([soft_label], device=device)
                    )
                    neg_loss.backward()
                    grad_norm = (
                        sum(
                            p.grad.norm(2).item() ** 2
                            for p in student.parameters()
                            if p.grad is not None
                        )
                        ** 0.5
                    )
                    optimizer.zero_grad()

                    new_candidates.append((d, p, soft_label, float(grad_norm)))
                    drug_count[drug2idx[d]] += 1
                    prot_count[prot2idx[p]] += 1

                evo_buffer = [x for x in evo_buffer if x[3] >= min_grad_contrib]
                evo_buffer.extend(new_candidates)
                seen = set()
                dedup = []
                for item in evo_buffer:
                    key = (item[0], item[1])
                    if key not in seen:
                        seen.add(key)
                        dedup.append(item)
                evo_buffer = dedup

                if len(evo_buffer) > max_buffer_size:
                    combined = [
                        0.6 * lbl + 0.4 * np.log1p(grad)
                        for _, _, lbl, grad in evo_buffer
                    ]
                    sorted_idx = torch.argsort(torch.tensor(combined), descending=True)
                    evo_buffer = [evo_buffer[i] for i in sorted_idx[-max_buffer_size:]]

                avg_score = (
                    np.mean([s for _, _, s, _ in evo_buffer]) if evo_buffer else 0.0
                )
                avg_grad = (
                    np.mean([g for _, _, _, g in evo_buffer]) if evo_buffer else 0.0
                )
                print(
                    f"Iter {it:02d} | Buffer: {len(evo_buffer):6d} | New: +{len(new_candidates):4d} | "
                    f"Avg score: {avg_score:.4f} | Avg grad: {avg_grad:.4f}"
                )

            combined = [
                0.6 * lbl + 0.4 * np.log1p(grad) for _, _, lbl, grad in evo_buffer
            ]
            sorted_idx = torch.argsort(torch.tensor(combined), descending=True)
            evo_buffer = [evo_buffer[i] for i in sorted_idx]
            hard_negs = [(d, p, 0.0) for d, p, _, _ in evo_buffer[:required_num]]
            final_avg = np.mean([s for _, _, s, _ in evo_buffer[:required_num]])
            print(
                f"[GRADIENT_EVO] Evolution complete: generated {len(hard_negs)} beneficial negatives with average difficulty {final_avg:.4f}"
            )

        elif mode == "cf":
            print("[Mode: CF PRO] Counterfactual sampling")

            if isinstance(feature_matrix, np.ndarray):
                feature_matrix = torch.from_numpy(feature_matrix).float()
            elif isinstance(feature_matrix, list):
                feature_matrix = torch.tensor(feature_matrix, dtype=torch.float32)
            feature_matrix = feature_matrix.to(device)
            if feature_matrix.dim() != 2:
                raise ValueError(
                    f"feature_matrix must be 2D, got {feature_matrix.shape}"
                )
            dim = feature_matrix.size(1)

            all_e = sorted({e for e, _ in pos_edges})
            all_p = sorted({p for _, p in pos_edges})
            if len(all_e) == 0 or len(all_p) == 0:
                raise ValueError("pos_edges is empty")

            e_idx_map = {e: i for i, e in enumerate(all_e)}
            p_idx_map = {p: i for i, p in enumerate(all_p)}

            pos_e_ids = torch.tensor(
                [e_idx_map[e] for e, _ in pos_edges], device=device, dtype=torch.long
            )
            pos_p_ids = torch.tensor(
                [p_idx_map[p] for _, p in pos_edges], device=device, dtype=torch.long
            )

            pos_e_emb = feature_matrix[torch.tensor(all_e, device=device)][pos_e_ids]
            pos_p_emb = feature_matrix[torch.tensor(all_p, device=device)][pos_p_ids]

            candidate_e_pool = torch.tensor(all_e, device=device)
            candidate_p_pool = torch.tensor(all_p, device=device)
            all_e_emb = feature_matrix[candidate_e_pool]
            all_p_emb = feature_matrix[candidate_p_pool]

            edge_set_tuple = set(edge_set)
            for e, p in pos_edges:
                edge_set_tuple.add((e, p))

            if neg_edges is not None and len(neg_edges) > 0:
                print(
                    f"Detected a neg_edges pool with {len(neg_edges):,} entries; enabling fast candidate-pool mining"
                )
                candidate_pool = [
                    (e, p) for e, p in neg_edges if (e, p) not in forbidden
                ]
                if len(candidate_pool) == 0:
                    raise ValueError(
                        "All neg_edges are known edges; the candidate pool is empty"
                    )
                use_pool_mode = True
                print(f"  -> Valid candidates after filtering: {len(candidate_pool):,}")
            else:
                print("neg_edges not provided; enabling full-graph matrix search")
                use_pool_mode = False

            class DualCounterfactualGenerator(nn.Module):
                def __init__(self, dim, dropout=0.1):
                    super().__init__()
                    self.proj_e = nn.Linear(dim, dim, bias=False)
                    self.proj_p = nn.Linear(dim, dim, bias=False)
                    self.res_e = nn.Sequential(
                        nn.Linear(dim, dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(dim, dim),
                    )
                    self.res_p = nn.Sequential(
                        nn.Linear(dim, dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(dim, dim),
                    )
                    self.out_e = nn.Linear(dim, dim, bias=False)
                    self.out_p = nn.Linear(dim, dim, bias=False)
                    for m in [self.proj_e, self.proj_p, self.out_e, self.out_p]:
                        nn.init.xavier_uniform_(m.weight, gain=0.01)

                def forward(self, e_emb, p_emb):
                    de = self.out_e(self.res_e(self.proj_e(p_emb)) + self.proj_e(p_emb))
                    dp = self.out_p(self.res_p(self.proj_p(e_emb)) + self.proj_p(e_emb))
                    return e_emb + de, p_emb + dp

            class SimpleClassifier(nn.Module):
                def __init__(self, dim, dropout=0.1):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(dim * 2, dim),
                        nn.GELU(),
                        nn.LayerNorm(dim),
                        nn.Dropout(dropout),
                        nn.Linear(dim, 1),
                    )

                def forward(self, e, p):
                    x = torch.cat([e, p], dim=-1)
                    logits = self.net(x).squeeze(-1)
                    return torch.sigmoid(logits), logits

            generator = DualCounterfactualGenerator(dim).to(device)
            classifier = SimpleClassifier(dim).to(device)
            g_opt = torch.optim.Adam(generator.parameters(), lr=2e-3, weight_decay=1e-5)
            c_opt = torch.optim.Adam(classifier.parameters(), lr=2e-3)

            l2_lambda = 1.0
            pretrain_steps = 1000
            phi = 0.2
            psi = 0.5
            upper_weight = 4.0

            print(
                f"\n[Mode: {mode}] difficulty={difficulty:.2f} (0=easy, 1=hard) | phi={phi} psi={psi}"
            )

            pbar = tqdm(range(pretrain_steps), desc="Training Generator")
            for step in pbar:
                g_opt.zero_grad()
                c_opt.zero_grad()

                cf_e, cf_p = generator(pos_e_emb, pos_p_emb)

                l2_loss = F.mse_loss(cf_e, pos_e_emb) + F.mse_loss(cf_p, pos_p_emb)

                pos_prob, _ = classifier(pos_e_emb, pos_p_emb)
                neg_prob, _ = classifier(cf_e, cf_p)

                loss = 0.0

                loss_pos = F.relu(1.0 - pos_prob).mean()
                lower_vio = F.relu(phi - neg_prob)
                upper_vio = F.relu(neg_prob - psi)
                boundary_loss = lower_vio.mean() + upper_weight * upper_vio.mean()

                loss = l2_lambda * l2_loss + boundary_loss + 0.1 * loss_pos

                loss.backward()
                torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)

                g_opt.step()
                c_opt.step()

                pbar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    l2_loss=f"{l2_loss.item():.4f}",
                    boundary_loss=f"{boundary_loss.item():.4f}",
                    loss_pos=f"{loss_pos.item():.4f}",
                    pos_prob=f"{pos_prob.mean().item():.4f}",
                    neg_prob=f"{neg_prob.mean().item():.4f}",
                )

            generator.eval()
            with torch.no_grad():
                cf_e_all, cf_p_all = generator(pos_e_emb, pos_p_emb)
                cf_e_norm = F.normalize(cf_e_all, dim=1).cpu()
                cf_p_norm = F.normalize(cf_p_all, dim=1).cpu()

            diversity_alpha = 0.25

            print(
                "[Matrix mining] Negative difficulty ->",
                "easiest"
                if difficulty < 0.2
                else "easy"
                if difficulty < 0.4
                else "medium"
                if difficulty < 0.6
                else "hard"
                if difficulty < 0.8
                else "hardest",
            )

            if use_pool_mode:
                cand_e_ids = torch.tensor(
                    [e_idx_map[e] for e, _ in candidate_pool], device="cpu"
                )
                cand_p_ids = torch.tensor(
                    [p_idx_map[p] for _, p in candidate_pool], device="cpu"
                )

                all_e_tensor = torch.tensor(all_e, device=device)
                all_p_tensor = torch.tensor(all_p, device=device)
                cand_e_emb = F.normalize(
                    feature_matrix[all_e_tensor][cand_e_ids], dim=1
                ).cpu()
                cand_p_emb = F.normalize(
                    feature_matrix[all_p_tensor][cand_p_ids], dim=1
                ).cpu()

                M = len(candidate_pool)
                neg_edges = []
                cand_sum = cand_e_emb + cand_p_emb

                count_e = torch.zeros(M, dtype=torch.long)
                count_p = torch.zeros(M, dtype=torch.long)
                used_idx = set()

                for i in tqdm(
                    range(len(pos_edges)), desc="CF Mining (Pool)", leave=False
                ):
                    if len(neg_samples) >= required_num:
                        break

                    cf_sum = cf_e_norm[i] + cf_p_norm[i]
                    sims = torch.cosine_similarity(cf_sum.unsqueeze(0), cand_sum, dim=1)

                    score = (2.0 * difficulty - 1.0) * sims

                    penalty = diversity_alpha * (
                        torch.log1p(count_e.float()) + torch.log1p(count_p.float())
                    )
                    score = score - penalty

                    if used_idx:
                        mask = torch.ones_like(score, dtype=torch.bool)
                        mask[list(used_idx)] = False
                        score = score.masked_fill(~mask, -float("inf"))

                    best_idx = torch.argmax(score).item()
                    if score[best_idx] == -float("inf"):
                        continue

                    best_e, best_p = candidate_pool[best_idx]
                    neg_edges.append((best_e, best_p, 0.0))
                    used_idx.add(best_idx)
                    count_e[best_idx] += 1
                    count_p[best_idx] += 1

            else:
                all_e_norm = F.normalize(all_e_emb, dim=1).cpu()
                all_p_norm = F.normalize(all_p_emb, dim=1).cpu()

                N_e, N_p = len(all_e), len(all_p)
                invalid_mask = torch.zeros(N_e, N_p, dtype=torch.bool, device="cpu")
                for e, p in edge_set_tuple:
                    if e in e_idx_map and p in p_idx_map:
                        invalid_mask[e_idx_map[e], p_idx_map[p]] = True

                count_e = torch.zeros(N_e, dtype=torch.long)
                count_p = torch.zeros(N_p, dtype=torch.long)
                used_pairs = set()
                neg_edges = []

                print(
                    "[Matrix mining] Negative difficulty ->",
                    "easiest"
                    if difficulty < 0.2
                    else "easy"
                    if difficulty < 0.4
                    else "medium"
                    if difficulty < 0.6
                    else "hard"
                    if difficulty < 0.8
                    else "hardest",
                )

                for idx in tqdm(range(len(pos_edges)), desc="Mining Negatives"):
                    if len(neg_edges) >= required_num:
                        break

                    sim_e = torch.mm(cf_e_norm[idx : idx + 1], all_e_norm.t()).squeeze(
                        0
                    )
                    sim_p = torch.mm(cf_p_norm[idx : idx + 1], all_p_norm.t()).squeeze(
                        0
                    )

                    raw_score = sim_e.unsqueeze(1) + sim_p.unsqueeze(0)

                    score_matrix = (2.0 * difficulty - 1.0) * raw_score

                    penalty = diversity_alpha * (
                        torch.log1p(count_e.float()).unsqueeze(1)
                        + torch.log1p(count_p.float()).unsqueeze(0)
                    )
                    score_matrix = score_matrix - penalty

                    mask = invalid_mask.clone()
                    for ue, up in used_pairs:
                        if ue in e_idx_map and up in p_idx_map:
                            mask[e_idx_map[ue], p_idx_map[up]] = True
                    score_matrix.masked_fill_(mask, -float("inf"))

                    best_score, flat_idx = torch.max(score_matrix.flatten(), dim=0)
                    if best_score == -float("inf"):
                        continue

                    i, j = flat_idx.item() // N_p, flat_idx.item() % N_p
                    best_e, best_p = all_e[i], all_p[j]

                    count_e[i] += 1
                    count_p[j] += 1
                    used_pairs.add((best_e, best_p))
                    neg_edges.append((best_e, best_p, 0))

            hard_negs = neg_edges[:required_num]
            print(
                f"[CF PRO] Generated {len(hard_negs)} counterfactual hard negatives "
                f"({'candidate-pool' if use_pool_mode else 'full-graph'} mode, difficulty={difficulty:.2f})"
            )

        elif mode == "similarity":
            print(
                f"[Mode: SIMILARITY] Mining the top-{sim_topk_per_pos} most similar negatives per positive with a diversity penalty"
            )

            if neg_edges is not None:
                print("Using user-provided neg_edges as the negative candidate pool")
                if isinstance(feature_matrix, np.ndarray):
                    feature_matrix = torch.from_numpy(feature_matrix).float()
                feature_matrix = feature_matrix.to(device)

                all_drugs = sorted({d for d, _ in pos_edges})
                all_prots = sorted({p for _, p in pos_edges})
                drug2idx = {d: i for i, d in enumerate(all_drugs)}
                prot2idx = {p: i for i, p in enumerate(all_prots)}
                n_drug = len(all_drugs)
                n_prot = len(all_prots)

                drug_emb = feature_matrix[[drug2idx[d] for d in all_drugs]].to(device)
                prot_emb = feature_matrix[[prot2idx[p] + n_drug for p in all_prots]].to(
                    device
                )

                forbidden = {(d, p) for d, p in edge_set}
                candidate_pool = [
                    (d, p) for d, p in neg_edges if (d, p) not in forbidden
                ]
                if len(candidate_pool) == 0:
                    raise ValueError("The candidate pool is empty")
                print(f"Negative candidate pool size: {len(candidate_pool):,}")

                batch_size = min(32768, len(candidate_pool))
                cand_sum_list = []
                for start in range(0, len(candidate_pool), batch_size):
                    end = start + batch_size
                    d_batch = drug_emb[
                        torch.tensor(
                            [drug2idx[d] for d, _ in candidate_pool[start:end]],
                            device=device,
                        )
                    ]
                    p_batch = prot_emb[
                        torch.tensor(
                            [prot2idx[p] for _, p in candidate_pool[start:end]],
                            device=device,
                        )
                    ]
                    sum_batch = F.normalize(d_batch, dim=1) + F.normalize(
                        p_batch, dim=1
                    )
                    cand_sum_list.append(sum_batch)
                cand_sum = torch.cat(cand_sum_list, dim=0)

                pos_d_idx = torch.tensor(
                    [drug2idx[d] for d, _ in pos_edges], device=device
                )
                pos_p_idx = torch.tensor(
                    [prot2idx[p] for _, p in pos_edges], device=device
                )
                pos_d_emb = F.normalize(drug_emb[pos_d_idx], dim=1)
                pos_p_emb = F.normalize(prot_emb[pos_p_idx], dim=1)
                pos_sum = pos_d_emb + pos_p_emb

                M = len(pos_edges)
                C = len(candidate_pool)

                drug_count = torch.zeros(n_drug, device=device)
                prot_count = torch.zeros(n_prot, device=device)

                selected_pairs = []
                seen_pairs = set()

                print(f"Mining similar negatives for {M} positive samples...")
                for i in tqdm(range(M), desc="Similarity Mining"):
                    if len(selected_pairs) >= required_num:
                        break

                    query = pos_sum[i : i + 1]
                    all_scores = []
                    sim_batch_size = 65536
                    for start in range(0, C, sim_batch_size):
                        end = min(start + sim_batch_size, C)
                        batch_cand = cand_sum[start:end]
                        sim = F.cosine_similarity(query, batch_cand, dim=1)
                        all_scores.append(sim)
                    scores = torch.cat(all_scores)

                    penalty = diversity_alpha * (
                        torch.log1p(
                            drug_count[
                                torch.tensor(
                                    [drug2idx[d] for d, _ in candidate_pool],
                                    device=device,
                                )
                            ]
                        )
                        + torch.log1p(
                            prot_count[
                                torch.tensor(
                                    [prot2idx[p] for _, p in candidate_pool],
                                    device=device,
                                )
                            ]
                        )
                    )
                    final_scores = scores - penalty

                    mask = torch.ones(C, dtype=torch.bool, device=device)
                    for j, (d, p) in enumerate(candidate_pool):
                        if (d, p) in seen_pairs or (d, p) in forbidden:
                            mask[j] = False
                    final_scores = final_scores.masked_fill(~mask, -float("inf"))

                    k = min(sim_topk_per_pos, mask.sum().item())
                    if k <= 0:
                        continue

                    top_vals, top_idx = torch.topk(final_scores, k=k, largest=True)
                    for idx in top_idx:
                        d, p = candidate_pool[idx.item()]
                        if (d, p) not in seen_pairs:
                            selected_pairs.append((d, p, 0.0))
                            seen_pairs.add((d, p))
                            drug_count[drug2idx[d]] += 1
                            prot_count[prot2idx[p]] += 1
                            if len(selected_pairs) >= required_num:
                                break

                hard_negs = selected_pairs[:required_num]
                print(f"[SIMILARITY] Generated {len(hard_negs)} similar hard negatives")
            else:
                print(
                    "neg_edges not provided; repeatedly scan pos_edges, hold e fixed, and replace p by orig_p similarity"
                )

                all_e = {e for e, _ in pos_edges}
                all_p = {p for _, p in pos_edges}
                all_p_list = list(all_p)

                node_to_neighbors = defaultdict(set)
                for a, b in edge_set:
                    node_to_neighbors[a].add(b)
                    node_to_neighbors[b].add(a)

                if isinstance(feature_matrix, torch.Tensor):
                    feature_matrix = feature_matrix.cpu().numpy()

                try:
                    p_feats = feature_matrix[all_p_list]
                except IndexError:
                    raise ValueError("Attribute ID is outside the feature_matrix range")

                p_norms = np.sum(p_feats**2, axis=1)
                p_to_idx = {p: i for i, p in enumerate(all_p_list)}

                distance_lower_bound = 2.5
                percentile_threshold = 10
                max_rounds = 3

                candidate_neg = set()
                hard_negs = []

                round_count = 0
                while len(hard_negs) < required_num and round_count < max_rounds:
                    round_count += 1
                    newly_added = 0

                    for e, orig_p in pos_edges:
                        if len(hard_negs) >= required_num:
                            break

                        if orig_p not in p_to_idx:
                            continue

                        orig_idx = p_to_idx[orig_p]
                        orig_feat = p_feats[orig_idx]
                        orig_norm = p_norms[orig_idx]

                        dot_products = np.dot(p_feats, orig_feat)
                        squared_dists = p_norms + orig_norm - 2 * dot_products
                        squared_dists = np.clip(squared_dists, 0, None)
                        dists_to_orig = np.sqrt(squared_dists)

                        valid_mask = np.ones(len(all_p_list), dtype=bool)
                        valid_mask[orig_idx] = False

                        connected_ps = node_to_neighbors.get(e, set())
                        for i, p in enumerate(all_p_list):
                            if p in connected_ps:
                                valid_mask[i] = False

                        similarity_mask = (dists_to_orig >= distance_lower_bound) & (
                            dists_to_orig < percentile_threshold
                        )

                        total_mask = valid_mask & similarity_mask
                        candidate_indices = np.where(total_mask)[0]

                        if len(candidate_indices) == 0:
                            continue

                        np.random.shuffle(candidate_indices)
                        for idx in candidate_indices:
                            new_p = all_p_list[idx]
                            neg_edge = (int(e), int(new_p))
                            if (
                                neg_edge not in edge_set
                                and neg_edge not in candidate_neg
                            ):
                                candidate_neg.add(neg_edge)
                                hard_negs.append((e, new_p, 0.0))
                                newly_added += 1
                                break

                    if newly_added == 0:
                        break

                hard_negs = hard_negs[:required_num]
                print(
                    f"[MULTI-ROUND] Generated {len(hard_negs)} negatives after {round_count} rounds"
                )

        if mix_ratios is not None and 0 < mix_ratios < 1:
            hard_num = int(required_num * mix_ratios)
            random_num = required_num - hard_num

            hard_part = hard_negs[:hard_num]
            hard_set = set((d, p) for d, p, _ in hard_part)

            random_part = _sample_random_negatives(random_num, hard_set)
            final_negs = hard_part + random_part

            if len(final_negs) < required_num:
                remaining = required_num - len(final_negs)
                extra_hard = [
                    x for x in hard_negs[hard_num:] if (x[0], x[1]) not in hard_set
                ][:remaining]
                final_negs.extend(extra_hard)

            print(
                f"[MIX] Final: {len(hard_part)} hard + {len(random_part)} random = {len(final_negs)} total"
            )
        else:
            final_negs = hard_negs

        return final_negs

    import numpy as np
    from sklearn.metrics.pairwise import euclidean_distances

    def calculate_edge_similarity(candidate_edges, pos_edges, feature_matrix):
        """Compute mean Euclidean distance to positive edges; smaller values are more similar."""
        if not pos_edges or not candidate_edges:
            return []

        pos_features = []
        for e, p in pos_edges:
            e_feat = feature_matrix[e]
            p_feat = feature_matrix[p]
            pos_features.append(np.concatenate([e_feat, p_feat]))
        pos_features = np.array(pos_features)

        candidate_features = []
        for e, p in candidate_edges:
            e_feat = feature_matrix[e]
            p_feat = feature_matrix[p]
            candidate_features.append(np.concatenate([e_feat, p_feat]))
        candidate_features = np.array(candidate_features)

        dist_matrix = euclidean_distances(candidate_features, pos_features)

        avg_distances = np.mean(dist_matrix, axis=1)

        return avg_distances

    input_csv = downstream_dir / input_csv
    if input_csv.exists():
        df = pd.read_csv(input_csv)
        new_nodes = []
        new_edges = []
        current_index_num = max_node_index_num + 1
        current_encoding = max_encoding + 1
        processed_pairs = []

        e_ids = df["E"].drop_duplicates().tolist()
        p_ids = df["P"].drop_duplicates().tolist()

        new_e_ids = [str(eid) for eid in e_ids if str(eid) not in node_info]
        new_p_ids = [str(pid) for pid in p_ids if str(pid) not in node_info]

        if new_e_ids:
            new_e_df = features[features["id"].isin(new_e_ids)]
            if len(new_e_df) != len(new_e_ids):
                missing = set(new_e_ids) - set(new_e_df["id"])
                raise ValueError(f"Node {missing} is missing from the feature file")

            new_e_feats = new_e_df.iloc[:, 1:].values
            new_e_x = torch.tensor(new_e_feats, dtype=torch.float)
            data.x = torch.cat([data.x, new_e_x])

            new_e_y = torch.zeros(len(new_e_ids), dtype=torch.long)
            data.y = torch.cat([data.y, new_e_y])

            new_e_index_nums = list(
                range(current_index_num, current_index_num + len(new_e_ids))
            )
            new_e_encodings = list(
                range(current_encoding, current_encoding + len(new_e_ids))
            )

            new_e_node_indices = [f"E{num}" for num in new_e_index_nums]

            for eid, node_index, enc in zip(
                new_e_ids, new_e_node_indices, new_e_encodings
            ):
                node_info[eid] = (node_index, enc, "exposure")

            new_nodes.extend(
                [
                    f"{node_index}\t{enc}\texposure\t{eid}\n"
                    for eid, node_index, enc in zip(
                        new_e_ids, new_e_node_indices, new_e_encodings
                    )
                ]
            )

            current_index_num += len(new_e_ids)
            current_encoding += len(new_e_ids)

        if new_p_ids:
            new_p_df = features[features["id"].isin(new_p_ids)]
            if len(new_p_df) != len(new_p_ids):
                missing = set(new_p_ids) - set(new_p_df["id"])
                raise ValueError(f"Node {missing} is missing from the feature file")

            new_p_feats = new_p_df.iloc[:, 1:].values
            new_p_x = torch.tensor(new_p_feats, dtype=torch.float)
            data.x = torch.cat([data.x, new_p_x])

            new_p_y = torch.ones(len(new_p_ids), dtype=torch.long)
            data.y = torch.cat([data.y, new_p_y])

            new_p_index_nums = list(
                range(current_index_num, current_index_num + len(new_p_ids))
            )
            new_p_encodings = list(
                range(current_encoding, current_encoding + len(new_p_ids))
            )

            new_p_node_indices = [f"P{num}" for num in new_p_index_nums]

            for pid, node_index, enc in zip(
                new_p_ids, new_p_node_indices, new_p_encodings
            ):
                node_info[pid] = (node_index, enc, "protein")

            new_nodes.extend(
                [
                    f"{node_index}\t{enc}\tprotein\t{pid}\n"
                    for pid, node_index, enc in zip(
                        new_p_ids, new_p_node_indices, new_p_encodings
                    )
                ]
            )

            current_index_num += len(new_p_ids)
            current_encoding += len(new_p_ids)

        id_to_enc = {k: v[1] for k, v in node_info.items()}

        df["E"] = df["E"].astype(str)
        df["P"] = df["P"].astype(str)
        df["e_enc"] = df["E"].map(id_to_enc)
        df["p_enc"] = df["P"].map(id_to_enc)

        edge_set = set(zip(data.edge_index[0].tolist(), data.edge_index[1].tolist()))

        candidates = list(zip(df["e_enc"], df["p_enc"]))
        exists_list = [cand in edge_set for cand in candidates]
        df["edge_exists"] = exists_list

        new_edges_mask = (~df["edge_exists"]) & (df["label"] == 1)
        new_edges = list(
            zip(df.loc[new_edges_mask, "e_enc"], df.loc[new_edges_mask, "p_enc"])
        )

        processed_pairs = list(zip(df["e_enc"], df["p_enc"], df["label"]))

        if new_nodes:
            with open(mapping_file, "a") as f:
                f.writelines(new_nodes)

        if new_edges:
            new_edge_index = torch.tensor(new_edges, dtype=torch.long).t()
            data.edge_index = torch.cat(
                [data.edge_index, new_edge_index, new_edge_index.flip([0])], dim=1
            )

            edges_file = raw_dir / "BioLink_edges.tsv"
            version_date = datetime.now().strftime("v%Y.%m.%d")

            enc_to_id = {v[1]: k for k, v in node_info.items()}
            enc_to_node_index = {v[1]: v[0] for k, v in node_info.items()}

            if new_edges:
                e_encs, p_encs = zip(*new_edges)
                e_ids = [enc_to_id[e_enc] for e_enc in e_encs]
                p_ids = [enc_to_id[p_enc] for p_enc in p_encs]

                e_node_indices = [enc_to_node_index[e_enc] for e_enc in e_encs]
                p_node_indices = [enc_to_node_index[p_enc] for p_enc in p_encs]

                new_edges_data = pd.DataFrame(
                    {
                        "x_index": e_node_indices,
                        "y_index": p_node_indices,
                        "source": ["newdata"] * len(new_edges),
                        "version": [version_date] * len(new_edges),
                        "relation": ["exposure_protein"] * len(new_edges),
                        "x_type": ["exposure"] * len(new_edges),
                        "y_type": ["protein"] * len(new_edges),
                        "remarks": [""] * len(new_edges),
                    }
                )
            else:
                new_edges_data = pd.DataFrame(
                    columns=[
                        "x_index",
                        "y_index",
                        "source",
                        "version",
                        "relation",
                        "x_type",
                        "y_type",
                        "remarks",
                    ]
                )

            new_edges_data.to_csv(
                edges_file,
                mode="a",
                sep="\t",
                header=not edges_file.exists(),
                index=False,
            )

        if new_nodes:
            np.savetxt(
                raw_dir / "BioLink_feature.txt",
                data.x.numpy(),
                delimiter="\t",
                fmt="%.8g",
                encoding="utf-8",
            )

        if overwrite_data:
            torch.save(data, processed_dir / "data.pt")

        positive = [p for p in processed_pairs if p[2] == 1]
        pos_exposure = [edge[0] for edge in positive]
        pos_protein = [edge[1] for edge in positive]
        pos_edges = list(zip(pos_exposure, pos_protein))
        existing_negative = [p for p in processed_pairs if p[2] == 0]
        required_negative = int(len(positive) * negative_ratio)
        additional_needed = required_negative - len(existing_negative)

        if additional_needed > 0:
            print(f"Adding {additional_needed} hard negatives (mode: {negative_mode})")
            edge_set = set(
                zip(data.edge_index[0].tolist(), data.edge_index[1].tolist())
            )

            feature_matrix = data.x.numpy()
            new_negatives = generate_hard_negatives(
                pos_edges=pos_edges,
                edge_set=edge_set,
                required_num=additional_needed,
                feature_matrix=feature_matrix,
                neg_edges=None,
                mode=mode,
                hard_per_iter=hard_per_iter,
                max_iters=max_iters,
                diversity_alpha=diversity_alpha,
            )

            existing_negative += new_negatives

        final_pairs = positive + existing_negative
    else:
        encoding_to_type = {enc: t for nid, (_, enc, t) in node_info.items()}

        valid_edges = []
        for src, dst in data.edge_index.t().tolist():
            src_type = encoding_to_type.get(src, "")
            dst_type = encoding_to_type.get(dst, "")
            if {src_type, dst_type} == {"exposure", "protein"}:
                valid_edges.append((min(src, dst), max(src, dst)))

        unique_edges = list(set(valid_edges))
        random.shuffle(unique_edges)
        if len(unique_edges) < sample_size:
            raise ValueError(
                f"Insufficient positives: required {sample_size}, found {len(unique_edges)}"
            )
        selected_pos = random.sample(unique_edges, sample_size)
        positive = [(s, d, 1) for s, d in selected_pos]
        pos_exposure = [edge[0] for edge in positive]
        pos_protein = [edge[1] for edge in positive]
        pos_edges = list(zip(pos_exposure, pos_protein))

        required_negative = int(sample_size * negative_ratio)
        edge_set = set(zip(data.edge_index[0].tolist(), data.edge_index[1].tolist()))

        feature_matrix = data.x.numpy()
        negative = generate_hard_negatives(
            pos_edges=pos_edges,
            edge_set=edge_set,
            required_num=additional_needed,
            feature_matrix=feature_matrix,
            neg_edges=None,
            mode=mode,
            hard_per_iter=hard_per_iter,
            max_iters=max_iters,
            diversity_alpha=diversity_alpha,
        )

        final_pairs = positive + negative

    pd.DataFrame(final_pairs, columns=["E", "P", "label"]).to_csv(
        output_file, sep="\t", index=False, header=False
    )

    print(f"Dataset generated: {output_file}")


def generate_pretrain_dataset(
    data_root="data/BioLink",
    negative_ratio=1.0,
    sample_size=100,
    overwrite_data=True,
    train_mode="Transductive",
    negative_mode="similarity",
    similarity_top_percent=0.2,
    input_samples_file="input_sample.csv",
    test_samples_file="test_sample.txt",
):
    """Generate prediction-specific train and test sets with configurable training and negative-sampling modes."""

    pre_dir = Path(data_root) / "pre"
    downstream_dir = Path(data_root) / "downstream"
    raw_dir = Path(data_root) / "raw"
    processed_dir = Path(data_root) / "processed"

    data, _, _ = load4node("BioLink")

    input_samples = pd.read_csv(pre_dir / input_samples_file)
    features = pd.read_csv(pre_dir / "input_feature.txt", sep=",", header=0)
    mapping_file = raw_dir / "BioLink_mapping.txt"
    node_info = {}
    max_encoding = -1
    max_node_index_num = -1

    with open(mapping_file, "r") as f:
        next(f)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                node_index_str = parts[0]
                encoding = int(parts[1])
                node_type = parts[2]
                composite_node_id = parts[3]

                index_num = int("".join(filter(str.isdigit, node_index_str)))
                max_node_index_num = max(max_node_index_num, index_num)

                node_id_parts = composite_node_id.split("^")
                unique_parts = []
                seen = set()
                for part in node_id_parts:
                    cleaned_part = part.strip()
                    if cleaned_part and cleaned_part not in seen:
                        seen.add(cleaned_part)
                        unique_parts.append(cleaned_part)

                value = (node_index_str, encoding, node_type)
                for part in unique_parts:
                    node_info[part] = value

                max_encoding = max(max_encoding, encoding)

    new_nodes = []
    new_encodings = set()
    current_index_num = max_node_index_num + 1
    current_encoding = max_encoding + 1

    features.columns = ["id"] + [f"f_{i}" for i in range(len(features.columns) - 1)]

    test_samples = []

    e_ids = input_samples["E"].drop_duplicates().tolist()
    p_ids = input_samples["P"].drop_duplicates().tolist()

    new_e_ids = [str(eid) for eid in e_ids if str(eid) not in node_info]
    new_p_ids = [str(pid) for pid in p_ids if str(pid) not in node_info]

    if new_e_ids:
        new_e_df = features[features["id"].isin(new_e_ids)]
        if len(new_e_df) != len(new_e_ids):
            missing = set(new_e_ids) - set(new_e_df["id"])
            raise ValueError(f"Node {missing} is missing from the feature file")

        new_e_feats = new_e_df.iloc[:, 1:].values
        new_e_x = torch.tensor(new_e_feats, dtype=torch.float)
        data.x = torch.cat([data.x, new_e_x])

        new_e_y = torch.zeros(len(new_e_ids), dtype=torch.long)
        data.y = torch.cat([data.y, new_e_y])

        new_e_index_nums = list(
            range(current_index_num, current_index_num + len(new_e_ids))
        )
        new_e_encodings = list(
            range(current_encoding, current_encoding + len(new_e_ids))
        )

        new_e_node_indices = [f"E{num}" for num in new_e_index_nums]

        for eid, node_index, enc in zip(new_e_ids, new_e_node_indices, new_e_encodings):
            node_info[eid] = (node_index, enc, "exposure")
            new_encodings.add(enc)

        new_nodes.extend(
            [
                f"{node_index}\t{enc}\texposure\t{eid}\n"
                for eid, node_index, enc in zip(
                    new_e_ids, new_e_node_indices, new_e_encodings
                )
            ]
        )

        current_index_num += len(new_e_ids)
        current_encoding += len(new_e_ids)

    if new_p_ids:
        new_p_df = features[features["id"].isin(new_p_ids)]
        if len(new_p_df) != len(new_p_ids):
            missing = set(new_p_ids) - set(new_p_df["id"])
            raise ValueError(f"Node {missing} is missing from the feature file")

        new_p_feats = new_p_df.iloc[:, 1:].values
        new_p_x = torch.tensor(new_p_feats, dtype=torch.float)
        data.x = torch.cat([data.x, new_p_x])

        new_p_y = torch.ones(len(new_p_ids), dtype=torch.long)
        data.y = torch.cat([data.y, new_p_y])

        new_p_index_nums = list(
            range(current_index_num, current_index_num + len(new_p_ids))
        )
        new_p_encodings = list(
            range(current_encoding, current_encoding + len(new_p_ids))
        )

        new_p_node_indices = [f"P{num}" for num in new_p_index_nums]

        for pid, node_index, enc in zip(new_p_ids, new_p_node_indices, new_p_encodings):
            node_info[pid] = (node_index, enc, "protein")
            new_encodings.add(enc)

        new_nodes.extend(
            [
                f"{node_index}\t{enc}\tprotein\t{pid}\n"
                for pid, node_index, enc in zip(
                    new_p_ids, new_p_node_indices, new_p_encodings
                )
            ]
        )

        current_index_num += len(new_p_ids)
        current_encoding += len(new_p_ids)

    id_to_enc = {k: v[1] for k, v in node_info.items()}

    input_samples["E"] = input_samples["E"].astype(str)
    input_samples["P"] = input_samples["P"].astype(str)
    input_samples["e_enc"] = input_samples["E"].map(id_to_enc)
    input_samples["p_enc"] = input_samples["P"].map(id_to_enc)

    edge_set = set(zip(data.edge_index[0].tolist(), data.edge_index[1].tolist()))

    candidates = list(zip(input_samples["e_enc"], input_samples["p_enc"]))
    exists_list = [cand in edge_set for cand in candidates]
    input_samples["edge_exists"] = exists_list

    test_samples = list(
        zip(input_samples["e_enc"], input_samples["p_enc"], input_samples["label"])
    )

    output_path = pre_dir / test_samples_file
    pd.DataFrame(test_samples, columns=["E", "P", "label"]).to_csv(
        output_path, sep="\t", index=False, header=False
    )

    if new_nodes:
        with open(mapping_file, "a") as f:
            f.writelines(new_nodes)

    if new_nodes:
        np.savetxt(
            raw_dir / "BioLink_feature.txt",
            data.x.numpy(),
            delimiter="\t",
            fmt="%.8g",
            encoding="utf-8",
        )

    if overwrite_data:
        torch.save(data, processed_dir / "data.pt")

    predict_e = [node_info[str(e)][1] for e in input_samples["E"].unique()]
    predict_p = [node_info[str(p)][1] for p in input_samples["P"].unique()]

    def precompute_network_metrics():
        degree_dict = defaultdict(int)
        all_nodes = set()
        for src, dst in data.edge_index.t().tolist():
            degree_dict[src] += 1
            degree_dict[dst] += 1
            all_nodes.add(src)
            all_nodes.add(dst)
        G = nx.Graph()
        G.add_nodes_from(all_nodes)
        G.add_edges_from(data.edge_index.t().tolist())
        return degree_dict, G

    degree_dict, G = precompute_network_metrics()
    feature_matrix = data.x.numpy()
    print(feature_matrix.shape)

    valid_edges = []

    if train_mode == "Transductive":
        allowed_e = predict_e
        allowed_p = predict_p
    elif train_mode == "Semi-inductive-e":
        allowed_e = predict_e
        allowed_p = [e[1] for e in node_info.values() if e[2] == "protein"]
    elif train_mode == "Semi-inductive-p":
        allowed_e = [e[1] for e in node_info.values() if e[2] == "exposure"]
        allowed_p = predict_p
    else:
        raise ValueError(f"Invalid training mode: {train_mode}")

    node_info_df = pd.DataFrame(
        [(k, v[1], v[2]) for k, v in node_info.items()],
        columns=["node_id", "encoding", "node_type"],
    )
    encoding_to_type = node_info_df.set_index("encoding")["node_type"]

    edge_df = pd.DataFrame(data.edge_index.t().numpy(), columns=["src", "dst"])

    edge_df = edge_df.merge(
        encoding_to_type.rename("src_type"), left_on="src", right_index=True, how="left"
    )
    edge_df = edge_df.merge(
        encoding_to_type.rename("dst_type"), left_on="dst", right_index=True, how="left"
    )

    ep_edge_df = edge_df[
        (edge_df["src_type"] == "exposure") & (edge_df["dst_type"] == "protein")
    ]

    required_pos = sample_size
    if train_mode == "Transductive":
        allowed_e_set = set(allowed_e)
        allowed_p_set = set(allowed_p)
        valid_edge_df = ep_edge_df[
            ep_edge_df["src"].isin(allowed_e_set)
            | ep_edge_df["dst"].isin(allowed_p_set)
        ]
    elif train_mode == "Semi-inductive-e":
        allowed_e_set = set(allowed_e)
        valid_edge_df = ep_edge_df[ep_edge_df["src"].isin(allowed_e_set)]
    elif train_mode == "Semi-inductive-p":
        allowed_p_set = set(allowed_p)
        valid_edge_df = ep_edge_df[ep_edge_df["dst"].isin(allowed_p_set)]

    valid_edge_df = valid_edge_df.drop_duplicates(subset=["src", "dst"])
    print(len(valid_edge_df))

    num_to_sample = min(len(valid_edge_df), required_pos)

    if num_to_sample > 0:
        src_freq = Counter(valid_edge_df["src"])
        dst_freq = Counter(valid_edge_df["dst"])

        weights = np.zeros(len(valid_edge_df))
        for i, row in enumerate(valid_edge_df.itertuples(index=False)):
            freq_src = src_freq[row.src] + 1
            freq_dst = dst_freq[row.dst] + 1
            if train_mode == "Transductive":
                weights[i] = 1 / np.sqrt(freq_src * freq_dst)
            elif train_mode == "Semi-inductive-e":
                weights[i] = 1 / freq_src
            elif train_mode == "Semi-inductive-p":
                weights[i] = 1 / freq_dst

        weights /= weights.sum()

        np.random.seed(42)
        sampled_indices = np.random.choice(
            len(valid_edge_df), size=num_to_sample, replace=False, p=weights
        )
        valid_edge_df = valid_edge_df.iloc[sampled_indices]

        valid_edges = [
            (row["src"], row["dst"], 1) for _, row in valid_edge_df.iterrows()
        ]

        sampled_src_freq = Counter(valid_edge_df["src"])
        sampled_dst_freq = Counter(valid_edge_df["dst"])
        print(
            f"Top 10 source-node frequencies after sampling: {sorted(sampled_src_freq.items(), key=lambda x: x[1], reverse=True)[:10]}"
        )
        print(
            f"Top 10 target-node frequencies after sampling: {sorted(sampled_dst_freq.items(), key=lambda x: x[1], reverse=True)[:10]}"
        )
    else:
        print(
            f"Warning: no positive samples are available; actual edge count is {len(valid_edge_df)}"
        )
        valid_edges = []

    if len(valid_edges) < required_pos:
        all_e = [e[1] for e in node_info.values() if e[2] == "exposure"]
        all_p = [e[1] for e in node_info.values() if e[2] == "protein"]
        all_e_feats = feature_matrix[all_e]
        all_p_feats = feature_matrix[all_p]
        predict_e_feats = feature_matrix[predict_e]
        predict_p_feats = feature_matrix[predict_p]

        e_freq = Counter(src for src, _, _ in valid_edges)
        p_freq = Counter(dst for _, dst, _ in valid_edges)

        if train_mode == "Transductive":
            e_distances = euclidean_distances(all_e_feats, predict_e_feats)
            e_min_distances = e_distances.min(axis=1)

            e_scores = np.array(
                [
                    dist / max(1, np.log1p(e_freq.get(all_e[i], 0)))
                    for i, dist in enumerate(e_min_distances)
                ]
            )
            e_indices = np.argsort(e_scores)[: int(len(all_e) * similarity_top_percent)]
            selected_e = [all_e[i] for i in e_indices]

            p_distances = euclidean_distances(all_p_feats, predict_p_feats)
            p_min_distances = p_distances.min(axis=1)
            p_scores = np.array(
                [
                    dist / max(1, np.log1p(p_freq.get(all_p[i], 0)))
                    for i, dist in enumerate(p_min_distances)
                ]
            )
            p_indices = np.argsort(p_scores)[: int(len(all_p) * similarity_top_percent)]
            selected_p = [all_p[i] for i in p_indices]
        elif train_mode == "Semi-inductive-e":
            e_distances = euclidean_distances(all_e_feats, predict_e_feats)
            e_min_distances = e_distances.min(axis=1)
            e_scores = np.array(
                [
                    dist / max(1, np.log1p(e_freq.get(all_e[i], 0)))
                    for i, dist in enumerate(e_min_distances)
                ]
            )
            e_indices = np.argsort(e_scores)[: int(len(all_e) * similarity_top_percent)]
            selected_e = [all_e[i] for i in e_indices]
            selected_p = all_p
        elif train_mode == "Semi-inductive-p":
            p_distances = euclidean_distances(all_p_feats, predict_p_feats)
            p_min_distances = p_distances.min(axis=1)
            p_scores = np.array(
                [
                    dist / max(1, np.log1p(p_freq.get(all_p[i], 0)))
                    for i, dist in enumerate(p_min_distances)
                ]
            )
            p_indices = np.argsort(p_scores)[: int(len(all_p) * similarity_top_percent)]
            selected_e = all_e
            selected_p = [all_p[i] for i in p_indices]

        if not selected_e or not selected_p:
            raise ValueError("Could not find enough similar exposure or protein nodes")

        valid_edges_set = set((src, dst) for src, dst, _ in valid_edges)
        additional_edge_df = ep_edge_df[
            ~ep_edge_df[["src", "dst"]].apply(tuple, axis=1).isin(valid_edges_set)
        ]

        if train_mode == "Transductive":
            additional_edge_df = additional_edge_df[
                additional_edge_df["src"].isin(selected_e)
                | additional_edge_df["dst"].isin(selected_p)
            ]
        elif train_mode == "Semi-inductive-e":
            additional_edge_df = additional_edge_df[
                additional_edge_df["src"].isin(selected_e)
            ]
        elif train_mode == "Semi-inductive-p":
            additional_edge_df = additional_edge_df[
                additional_edge_df["dst"].isin(selected_p)
            ]

        print(
            f"Additional edge samples before deduplication: {len(additional_edge_df)}"
        )
        additional_edge_df = additional_edge_df.drop_duplicates(subset=["src", "dst"])
        print(f"Additional edge samples after deduplication: {len(additional_edge_df)}")

        num_to_sample = min(len(additional_edge_df), required_pos - len(valid_edges))

        if num_to_sample > 0:
            src_freq = Counter(additional_edge_df["src"])
            dst_freq = Counter(additional_edge_df["dst"])

            weights = np.zeros(len(additional_edge_df))
            for i, row in enumerate(additional_edge_df.itertuples(index=False)):
                freq_src = src_freq[row.src] + 1
                freq_dst = dst_freq[row.dst] + 1
                if train_mode == "Transductive":
                    weights[i] = 1 / np.sqrt(freq_src * freq_dst)
                elif train_mode == "Semi-inductive-e":
                    weights[i] = 1 / freq_src
                elif train_mode == "Semi-inductive-p":
                    weights[i] = 1 / freq_dst

            weights /= weights.sum()

            sampled_indices = np.random.choice(
                len(additional_edge_df), size=num_to_sample, replace=False, p=weights
            )
            additional_edge_df = additional_edge_df.iloc[sampled_indices]

            additional_edges = [
                (row["src"], row["dst"], 1) for _, row in additional_edge_df.iterrows()
            ]
        else:
            additional_edges = []

        valid_edges.extend(additional_edges)

        valid_edges_df = pd.DataFrame(valid_edges, columns=["src", "dst", "label"])
        print(f"Merged samples before deduplication: {len(valid_edges_df)}")
        valid_edges_df = valid_edges_df.drop_duplicates(subset=["src", "dst"])
        print(f"Merged samples after deduplication: {len(valid_edges_df)}")
        valid_edges = [
            (row["src"], row["dst"], row["label"])
            for _, row in valid_edges_df.iterrows()
        ]

        if len(valid_edges) < required_pos:
            raise ValueError(
                f"Insufficient positive samples: required {required_pos}, found {len(valid_edges)}"
            )

    enc_to_id = {v[1]: k.split("^")[0] for k, v in node_info.items()}

    output_samples = [
        (enc_to_id[e_enc], enc_to_id[p_enc], label)
        for e_enc, p_enc, label in valid_edges
    ]

    output_df = pd.DataFrame(output_samples, columns=["E", "P", "label"])
    print(f"Training samples before deduplication: {len(output_df)}")
    output_df = output_df.drop_duplicates(subset=["E", "P"])
    print(f"Training samples after deduplication: {len(output_df)}")

    output_path = downstream_dir / "train_input.csv"
    if output_path.exists():
        print(f"File {output_path} already exists, skipping save.")
    else:
        output_df.to_csv(output_path, index=False)
        print(f"File {output_path} saved successfully.")

    return valid_edges

import pickle

import pandas as pd
import torch


def preprocess_features(self, graphs_list):
    """
    Prepare the complete feature set:
    1. Process the existing GNN source and target features.
    2. Add global LM vectors [1, D] and local LM matrices [N, D].
    3. Record tar_lm_len for subsequent tar_batch construction.
    """
    if graphs_list is None or len(graphs_list) == 0:
        raise ValueError("Graphs list is None or empty")

    mapping_path = f"./data/{self.dataset_name}/raw/BioLink_mapping.txt"
    id_map = {}
    type_map = {}

    print(f"Loading mapping from: {mapping_path}")
    try:
        df_map = pd.read_csv(mapping_path, sep="\t")
        id_map = dict(zip(df_map["encoding"], df_map["id"]))
        if "type" in df_map.columns:
            type_map = dict(zip(df_map["encoding"], df_map["type"]))
    except Exception as e:
        print(f"Error loading mapping: {e}")
        return None

    compound_pkl_path = (
        f"./data/{self.dataset_name}/downstream/features/compound_UniMol_NoH.pkl"
    )
    protein_pkl_path = (
        f"./data/{self.dataset_name}/downstream/features/aas_ProtT5_XL_Uniref50.pkl"
    )

    print("Loading Feature PKLs (Vector + Matrix)...")
    try:
        with open(compound_pkl_path, "rb") as f:
            compound_features_dict = pickle.load(f)
        with open(protein_pkl_path, "rb") as f:
            protein_features_dict = pickle.load(f)
    except Exception as e:
        raise FileNotFoundError(f"Failed to load PKL features: {e}")

    src_input_dim = 384
    tar_input_dim = 128

    if not compound_features_dict:
        raise ValueError("Compound PKL is empty")

    first_cmp_val = next(iter(compound_features_dict.values()))
    src_lm_input_dim = first_cmp_val[0].shape[0]

    if not protein_features_dict:
        raise ValueError("Protein PKL is empty")
    first_prot_val = next(iter(protein_features_dict.values()))
    tar_lm_input_dim = first_prot_val[0].shape[0]

    print(f"LM Feature Dims: Src_LM={src_lm_input_dim}, Tar_LM={tar_lm_input_dim}")

    processed_graphs = []

    print("Processing graphs (Injecting Vector, Matrix & Length)...")
    for graph in graphs_list:
        self_loops = graph.edge_index[0] == graph.edge_index[1]
        self_loop_nodes = graph.edge_index[0][self_loops].unique()

        src_id, tar_id = None, None
        local_src_idx, local_tar_idx = -1, -1

        if len(self_loop_nodes) >= 2:
            c1 = self_loop_nodes[0]
            c2 = self_loop_nodes[1]

            if hasattr(graph, "original_indices"):
                g_idx_1 = graph.original_indices[c1].item()
                g_idx_2 = graph.original_indices[c2].item()

                t1 = type_map.get(g_idx_1)
                t2 = type_map.get(g_idx_2)

                if t1 == "exposure" and t2 == "protein":
                    local_src_idx, local_tar_idx = c1, c2
                    src_id = id_map.get(g_idx_1)
                    tar_id = id_map.get(g_idx_2)
                elif t2 == "exposure" and t1 == "protein":
                    local_src_idx, local_tar_idx = c2, c1
                    src_id = id_map.get(g_idx_2)
                    tar_id = id_map.get(g_idx_1)
                else:
                    local_src_idx, local_tar_idx = c1, c2
                    src_id = id_map.get(g_idx_1)
                    tar_id = id_map.get(g_idx_2)
            else:
                local_src_idx, local_tar_idx = c1, c2

        if src_id is not None and src_id in compound_features_dict:
            vec, mat = compound_features_dict[src_id]

            graph.src_lm_feature = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)

            graph.src_lm_len = torch.tensor([mat.shape[0]], dtype=torch.long)
            graph.src_lm_matrix = torch.tensor(mat, dtype=torch.float32)
        else:
            raise ValueError(f"Compound ID {src_id} not found!")

        if tar_id is not None:
            parts = tar_id.split("^")
            found = False
            for pid in parts:
                pid = pid.strip()
                if pid in protein_features_dict:
                    vec, mat = protein_features_dict[pid]

                    graph.tar_lm_feature = torch.tensor(
                        vec, dtype=torch.float32
                    ).unsqueeze(0)

                    graph.tar_lm_matrix = torch.tensor(mat, dtype=torch.float32)

                    graph.tar_lm_len = torch.tensor([mat.shape[0]], dtype=torch.long)

                    found = True
                    break
            if not found:
                raise ValueError(f"Protein ID {tar_id} not found!")
        else:
            raise ValueError("Graph has no target ID")

        graph.saved_edge_index = graph.edge_index.clone()
        graph.saved_index = graph.index

        if not hasattr(graph, "original_indices"):
            graph.original_indices = torch.arange(graph.x.size(0), dtype=torch.long)

        if local_src_idx != -1:
            graph.src_node_idx = torch.tensor(
                [local_src_idx], dtype=torch.long, device=graph.edge_index.device
            )
            graph.tar_node_idx = torch.tensor(
                [local_tar_idx], dtype=torch.long, device=graph.edge_index.device
            )
        else:
            graph.src_node_idx = torch.tensor(
                [-1], dtype=torch.long, device=graph.edge_index.device
            )
            graph.tar_node_idx = torch.tensor(
                [-1], dtype=torch.long, device=graph.edge_index.device
            )

        processed_graphs.append(graph)

    return (
        processed_graphs,
        src_input_dim,
        tar_input_dim,
        src_lm_input_dim,
        tar_lm_input_dim,
    )


def preprocess_features_test(self, graphs_list):
    """
    Prepare the complete feature set:
    1. Process the existing GNN source and target features.
    2. Add global LM vectors [1, D] and local LM matrices [N, D].
    3. Record tar_lm_len for subsequent tar_batch construction.
    """
    if graphs_list is None or len(graphs_list) == 0:
        raise ValueError("Graphs list is None or empty")

    mapping_path = f"./data/{self.dataset_name}/raw/BioLink_mapping.txt"
    id_map = {}
    type_map = {}

    print(f"Loading mapping from: {mapping_path}")
    try:
        df_map = pd.read_csv(mapping_path, sep="\t")
        id_map = dict(zip(df_map["encoding"], df_map["id"]))
        if "type" in df_map.columns:
            type_map = dict(zip(df_map["encoding"], df_map["type"]))
    except Exception as e:
        print(f"Error loading mapping: {e}")
        return None

    compound_pkl_path = (
        f"./data/{self.dataset_name}/pre/features/compound_UniMol_NoH.pkl"
    )
    protein_pkl_path = (
        f"./data/{self.dataset_name}/pre/features/aas_ProtT5_XL_Uniref50.pkl"
    )

    print("Loading Feature PKLs (Vector + Matrix)...")
    try:
        with open(compound_pkl_path, "rb") as f:
            compound_features_dict = pickle.load(f)
        with open(protein_pkl_path, "rb") as f:
            protein_features_dict = pickle.load(f)
    except Exception as e:
        raise FileNotFoundError(f"Failed to load PKL features: {e}")

    src_input_dim = 384
    tar_input_dim = 128

    if not compound_features_dict:
        raise ValueError("Compound PKL is empty")

    first_cmp_val = next(iter(compound_features_dict.values()))
    src_lm_input_dim = first_cmp_val[0].shape[0]

    if not protein_features_dict:
        raise ValueError("Protein PKL is empty")
    first_prot_val = next(iter(protein_features_dict.values()))
    tar_lm_input_dim = first_prot_val[0].shape[0]

    print(f"LM Feature Dims: Src_LM={src_lm_input_dim}, Tar_LM={tar_lm_input_dim}")

    processed_graphs = []

    print("Processing graphs (Injecting Vector, Matrix & Length)...")
    for graph in graphs_list:
        self_loops = graph.edge_index[0] == graph.edge_index[1]
        self_loop_nodes = graph.edge_index[0][self_loops].unique()

        src_id, tar_id = None, None
        local_src_idx, local_tar_idx = -1, -1

        if len(self_loop_nodes) >= 2:
            c1 = self_loop_nodes[0]
            c2 = self_loop_nodes[1]

            if hasattr(graph, "original_indices"):
                g_idx_1 = graph.original_indices[c1].item()
                g_idx_2 = graph.original_indices[c2].item()

                t1 = type_map.get(g_idx_1)
                t2 = type_map.get(g_idx_2)

                if t1 == "exposure" and t2 == "protein":
                    local_src_idx, local_tar_idx = c1, c2
                    src_id = id_map.get(g_idx_1)
                    tar_id = id_map.get(g_idx_2)
                elif t2 == "exposure" and t1 == "protein":
                    local_src_idx, local_tar_idx = c2, c1
                    src_id = id_map.get(g_idx_2)
                    tar_id = id_map.get(g_idx_1)
                else:
                    local_src_idx, local_tar_idx = c1, c2
                    src_id = id_map.get(g_idx_1)
                    tar_id = id_map.get(g_idx_2)
            else:
                local_src_idx, local_tar_idx = c1, c2

        if src_id is not None and src_id in compound_features_dict:
            vec, mat = compound_features_dict[src_id]

            graph.src_lm_feature = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)

            graph.src_lm_len = torch.tensor([mat.shape[0]], dtype=torch.long)
            graph.src_lm_matrix = torch.tensor(mat, dtype=torch.float32)
        else:
            raise ValueError(f"Compound ID {src_id} not found!")

        if tar_id is not None:
            parts = tar_id.split("^")
            found = False
            for pid in parts:
                pid = pid.strip()
                if pid in protein_features_dict:
                    vec, mat = protein_features_dict[pid]

                    graph.tar_lm_feature = torch.tensor(
                        vec, dtype=torch.float32
                    ).unsqueeze(0)

                    graph.tar_lm_matrix = torch.tensor(mat, dtype=torch.float32)

                    graph.tar_lm_len = torch.tensor([mat.shape[0]], dtype=torch.long)

                    found = True
                    break
            if not found:
                raise ValueError(f"Protein ID {tar_id} not found!")
        else:
            raise ValueError("Graph has no target ID")

        graph.saved_edge_index = graph.edge_index.clone()
        graph.saved_index = graph.index

        if not hasattr(graph, "original_indices"):
            graph.original_indices = torch.arange(graph.x.size(0), dtype=torch.long)

        if local_src_idx != -1:
            graph.src_node_idx = torch.tensor(
                [local_src_idx], dtype=torch.long, device=graph.edge_index.device
            )
            graph.tar_node_idx = torch.tensor(
                [local_tar_idx], dtype=torch.long, device=graph.edge_index.device
            )
        else:
            graph.src_node_idx = torch.tensor(
                [-1], dtype=torch.long, device=graph.edge_index.device
            )
            graph.tar_node_idx = torch.tensor(
                [-1], dtype=torch.long, device=graph.edge_index.device
            )

        processed_graphs.append(graph)

    return (
        processed_graphs,
        src_input_dim,
        tar_input_dim,
        src_lm_input_dim,
        tar_lm_input_dim,
    )

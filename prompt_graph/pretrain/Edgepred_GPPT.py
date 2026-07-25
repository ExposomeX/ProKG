import os
import time

import torch
import torch.nn as nn
from torch_geometric.loader import LinkNeighborLoader

from .base import PreTrain


class Edgepred_GPPT(PreTrain):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.num_neg = 1

        self.num_neighbors = [35, 20]

        self.loader = self.generate_loader_data()

        self.initialize_gnn(self.input_dim, self.hid_dim)

        self.graph_pred_linear = torch.nn.Linear(self.hid_dim, self.output_dim).to(
            self.device
        )

        self.criterion = nn.BCEWithLogitsLoss()

    def generate_loader_data(self):
        from prompt_graph.data.load4data import load4link_prediction_single_graph

        if self.dataset_name in ["BioLink", "ogbn-arxiv", "Flickr"]:
            self.data, edge_label, edge_index, self.input_dim, self.output_dim = (
                load4link_prediction_single_graph(self.dataset_name)
            )

            mapping_path = (
                f"./data/{self.dataset_name}/raw/{self.dataset_name}_mapping.txt"
            )
            node_types = torch.zeros(self.data.num_nodes, dtype=torch.long)
            type_map = {"exposure": 0, "protein": 1, "disease": 2, "go": 3}

            if os.path.exists(mapping_path):
                print(f"Loading node types from {mapping_path}...")
                with open(mapping_path, "r") as f:
                    first_line = f.readline()
                    f.seek(0)
                    if "encoding" in first_line or "type" in first_line:
                        next(f)
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 3:
                            nid = int(parts[1])
                            ntype_str = parts[2]
                            if ntype_str in type_map:
                                node_types[nid] = type_map[ntype_str]
            else:
                print("Warning: Mapping file not found!")

            self.data.node_type = node_types

            print(
                "Filtering edges: Selecting canonical edges (u < v) to avoid duplicates..."
            )

            src_idx, dst_idx = self.data.edge_index[0], self.data.edge_index[1]

            target_mask = src_idx < dst_idx
            target_edge_index = self.data.edge_index[:, target_mask]

            print(f"Original edges (Bidirectional): {self.data.edge_index.size(1)}")
            print(
                f"Training target edges (Unidirectional): {target_edge_index.size(1)}"
            )

            print("Initializing LinkNeighborLoader with Canonical Targets...")

            loader = LinkNeighborLoader(
                self.data,
                num_neighbors=self.num_neighbors,
                edge_label_index=target_edge_index,
                neg_sampling_ratio=0,
                batch_size=40960,
                shuffle=True,
                num_workers=self.num_workers,
            )
            return loader
        else:
            raise NotImplementedError

    def sample_type_aware_negatives(
        self, batch_node_types, pos_edge_index, num_neg, device
    ):
        """
        Fast type-constrained in-batch negative sampling.
        """
        num_pos = pos_edge_index.size(1)
        u_idx = pos_edge_index[0]
        v_idx = pos_edge_index[1]

        target_types = batch_node_types[v_idx]
        neg_candidates = torch.zeros(
            (num_pos, num_neg), dtype=torch.long, device=device
        )

        multiplier = 1e9
        pos_hash = u_idx * multiplier + v_idx
        unique_types = torch.unique(target_types)

        for type_id in unique_types:
            mask_pos = target_types == type_id
            count = mask_pos.sum().item()
            if count == 0:
                continue

            candidate_pool = (batch_node_types == type_id).nonzero(as_tuple=True)[0]
            if candidate_pool.numel() == 0:
                continue

            rand_indices = torch.randint(
                0, candidate_pool.numel(), (count, num_neg), device=device
            )
            sampled_neg_idx = candidate_pool[rand_indices]

            current_u = u_idx[mask_pos].view(-1, 1).expand(-1, num_neg)
            cand_hash = current_u * multiplier + sampled_neg_idx
            is_collision = torch.isin(cand_hash, pos_hash)

            if is_collision.any():
                num_collisions = is_collision.sum().item()
                new_rand = torch.randint(
                    0, candidate_pool.numel(), (num_collisions,), device=device
                )
                sampled_neg_idx[is_collision] = candidate_pool[new_rand]

            neg_candidates[mask_pos] = sampled_neg_idx

        return neg_candidates

    def pretrain_one_epoch(self):
        accum_loss, total_step = 0, 0
        device = self.device
        self.gnn.train()

        for step, batch in enumerate(self.loader):
            self.optimizer.zero_grad()
            batch = batch.to(device)

            z = self.gnn(batch.x, batch.edge_index)

            target_edge_index = batch.edge_label_index
            if target_edge_index.numel() == 0:
                continue

            u_idx = target_edge_index[0]
            v_idx = target_edge_index[1]

            neg_indices = self.sample_type_aware_negatives(
                batch_node_types=batch.node_type,
                pos_edge_index=target_edge_index,
                num_neg=self.num_neg,
                device=device,
            )

            neg_idx = neg_indices.view(-1)

            u_emb = self.graph_pred_linear(z[u_idx])
            v_pos_emb = self.graph_pred_linear(z[v_idx])
            v_neg_emb = self.graph_pred_linear(z[neg_idx])

            pos_score = torch.sum(u_emb * v_pos_emb, dim=1)

            neg_score = torch.sum(u_emb * v_neg_emb, dim=1)

            scores = torch.cat([pos_score, neg_score])

            labels = torch.cat(
                [torch.ones_like(pos_score), torch.zeros_like(neg_score)]
            )

            loss = self.criterion(scores, labels)

            loss.backward()
            self.optimizer.step()
            accum_loss += float(loss.item())
            total_step += 1

        return accum_loss / (total_step + 1e-12)

    def pretrain(self):
        num_epoch = self.epochs
        train_loss_min = 1e6
        patience = 30
        cnt_wait = 0

        print(
            f"Start Pretraining on {self.dataset_name} with Edgepred_GPPT (BCE, 1:1 Neg)..."
        )

        for epoch in range(1, num_epoch + 1):
            st_time = time.time()
            train_loss = self.pretrain_one_epoch()

            print(
                f"Edgepred_GPPT [Pretrain] Epoch {epoch}/{num_epoch} | Loss {train_loss:.5f} | "
                f"Cost {time.time() - st_time:.2f}s"
            )

            if train_loss < train_loss_min:
                train_loss_min = train_loss
                cnt_wait = 0
                folder_path = f"./Experiment/pre_trained_model/{self.dataset_name}"
                if not os.path.exists(folder_path):
                    os.makedirs(folder_path)

                torch.save(
                    self.gnn.state_dict(),
                    f"{folder_path}/Edgepred_GPPT.{self.gnn_type}.{self.hid_dim}hidden_dim.pth",
                )
                print("+++ model saved !")
            else:
                cnt_wait += 1
                if cnt_wait == patience:
                    print(f"Early stopping at {epoch} epoch!")
                    break
        return self.gnn

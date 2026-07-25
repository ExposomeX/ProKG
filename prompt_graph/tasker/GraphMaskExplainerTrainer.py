import copy
import math
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import LayerNorm, Linear, Parameter, init
from torch_geometric.loader import LinkNeighborLoader
from torch_geometric.utils import scatter
from tqdm import tqdm

from prompt_graph.utils import (
    FeatureFusion,
    act,
    preprocess_features,
    preprocess_features_test,
)

from .task import BaseTask

warnings.filterwarnings("ignore")


def get_edl_prob(logits):
    """
    Compute the positive-class probability using EDL evidence.
    """
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)

    evidence = F.softplus(logits)
    alpha = evidence + 1
    S = torch.sum(alpha, dim=1, keepdim=True)
    probs_distribution = alpha / S
    return probs_distribution[:, 1]


class SoftConcrete(nn.Module):
    def __init__(self, threshold=0.5, remove_key_parts=False, use_top_k=False, k=0.05):
        super(SoftConcrete, self).__init__()
        self.loc_bias = 3
        self.threshold = threshold
        self.remove_key_parts = remove_key_parts
        self.use_top_k = use_top_k
        self.k = k

    def forward(self, input_element, summarize_penalty=True):
        input_element = input_element + self.loc_bias
        penalty = torch.sigmoid(input_element)
        penalty_not_sum = copy.deepcopy(penalty.detach())
        clipped_s = self.clip(penalty)

        if self.use_top_k:
            num_elements_to_include = int(len(clipped_s) * self.k)
            num_elements_to_include = max(num_elements_to_include, 1)
            threshold = torch.topk(clipped_s, num_elements_to_include).values[-1]
        else:
            threshold = self.threshold

        if self.remove_key_parts:
            soft_concrete = (clipped_s < threshold).float()
        else:
            soft_concrete = (clipped_s > threshold).float()

        clipped_s_ = clipped_s + (soft_concrete - clipped_s).detach()

        if summarize_penalty:
            penalty = penalty.mean()

        return (
            clipped_s_,
            penalty,
            clipped_s,
            torch.sigmoid(input_element),
            penalty_not_sum,
        )

    def clip(self, x, min_val=0, max_val=1):
        return x.clamp(min_val, max_val)


class HardConcrete(nn.Module):
    def __init__(
        self,
        threshold=0.5,
        remove_key_parts=False,
        use_top_k=False,
        k=0.05,
        beta=1 / 3,
        gamma=-0.2,
        zeta=1.0,
        fix_temp=True,
        loc_bias=3,
    ):
        super(HardConcrete, self).__init__()
        self.temp = beta if fix_temp else Parameter(torch.zeros(1).fill_(beta))
        self.gamma = gamma
        self.zeta = zeta
        self.gamma_zeta_ratio = np.log(-gamma / zeta)
        self.loc_bias = loc_bias
        self.threshold = threshold
        self.remove_key_parts = remove_key_parts
        self.use_top_k = use_top_k
        self.k = k

    def forward(self, input_element, summarize_penalty=True):
        input_element = input_element + self.loc_bias

        if self.training:
            u = torch.empty_like(input_element).uniform_(1e-6, 1.0 - 1e-6)
            s = torch.sigmoid(
                (torch.log(u) - torch.log(1 - u) + input_element) / self.temp
            )
            penalty = torch.sigmoid(input_element - self.temp * self.gamma_zeta_ratio)
            penalty_not_sum = copy.deepcopy(penalty.detach())
        else:
            s = torch.sigmoid(input_element)
            penalty = torch.zeros_like(input_element)
            penalty_not_sum = copy.deepcopy(penalty)

        if summarize_penalty:
            penalty = penalty.mean()

        s = s * (self.zeta - self.gamma) + self.gamma
        clipped_s = self.clip(s)

        if self.use_top_k:
            num_elements_to_include = int(len(clipped_s) * self.k)
            num_elements_to_include = max(num_elements_to_include, 1)
            threshold = torch.topk(clipped_s, num_elements_to_include).values[-1]
        else:
            threshold = self.threshold

        if self.remove_key_parts:
            hard_concrete = (clipped_s < threshold).float()
        else:
            hard_concrete = (clipped_s > threshold).float()

        clipped_s_ = clipped_s + (hard_concrete - clipped_s).detach()

        return clipped_s_, penalty, clipped_s, penalty_not_sum

    def clip(self, x, min_val=0, max_val=1):
        return x.clamp(min_val, max_val)


class LagrangianOptimization:
    def __init__(
        self,
        original_optimizer,
        device,
        init_alpha=0.5,
        init_lambda=0.5,
        alpha_lr=1e-2,
        lambda_lr=1e-2,
        min_alpha=-2.0,
        max_alpha=30.0,
    ):
        self.device = device
        self.original_optimizer = original_optimizer
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha

        self.alpha = torch.tensor(init_alpha, device=device, requires_grad=True)

        self.lambda_v = torch.tensor(init_lambda, device=device, requires_grad=True)

        self.optimizer_multipliers = torch.optim.RMSprop(
            [self.alpha, self.lambda_v], lr=alpha_lr, centered=True
        )

    def update(self, f_penalty, g_div, g_sparsity):
        self.original_optimizer.zero_grad()
        self.optimizer_multipliers.zero_grad()

        alpha_p = torch.nn.functional.softplus(self.alpha)
        lambda_p = torch.nn.functional.softplus(self.lambda_v)

        loss = f_penalty + alpha_p * g_div + lambda_p * g_sparsity
        loss.backward()

        self.original_optimizer.step()

        self.alpha.grad *= -1
        self.lambda_v.grad *= -1
        self.optimizer_multipliers.step()

        self.alpha.data = torch.clamp(self.alpha.data, self.min_alpha, self.max_alpha)
        self.lambda_v.data = torch.clamp(
            self.lambda_v.data, self.min_alpha, self.max_alpha
        )

        return alpha_p.item(), lambda_p.item()


class MultipleInputsLayernormLinear(nn.Module):
    components = None

    def __init__(
        self,
        input_dims,
        output_dim,
        init_type="xavier",
        force_output_dim=None,
        requires_grad=True,
    ):
        super(MultipleInputsLayernormLinear, self).__init__()
        self.input_dims = input_dims
        self.output_dim = output_dim if force_output_dim is None else force_output_dim
        self.init_type = init_type
        self.components = len(input_dims)

        self.transforms = []
        self.layer_norms = []
        for i, input_dim in enumerate(input_dims):
            self.transforms.append(Linear(input_dim, output_dim, bias=False))
            self.layer_norms.append(LayerNorm(output_dim))

        self.transforms = nn.ModuleList(self.transforms)
        self.layer_norms = nn.ModuleList(self.layer_norms)
        self.full_bias = Parameter(torch.Tensor(output_dim))
        self.reset_parameters()

        if not requires_grad:
            for parameter in self.parameters():
                parameter.requires_grad = False

    def reset_parameters(self):
        fan_in = sum(self.input_dims)
        std = math.sqrt(2.0 / float(fan_in + self.output_dim))
        a = math.sqrt(3.0) * std
        for transform in self.transforms:
            if self.init_type == "xavier":
                init._no_grad_uniform_(transform.weight, -a, a)
            else:
                pass
        init.zeros_(self.full_bias)
        for layer_norm in self.layer_norms:
            layer_norm.reset_parameters()

    def forward(self, input_tensors):
        output = self.full_bias
        for component in range(self.components):
            transform = self.transforms[component]
            norm = self.layer_norms[component]
            output = output + norm(transform(input_tensors[component]))
        return output / self.components


class Squeezer(nn.Module):
    def forward(self, x):
        return x.squeeze(-1)


class GraphMASKExplainer(nn.Module):
    def __init__(
        self,
        gnn,
        prompt,
        answering,
        prompt_type,
        num_layers,
        hid_dim,
        device,
        threshold=0.5,
        remove_key_parts=False,
        use_top_k=False,
        k=0.05,
        gate_hidden_size=32,
        output_dim=2,
        mask_type="soft",
    ):
        super(GraphMASKExplainer, self).__init__()
        self.gnn = gnn
        self.prompt = prompt
        self.answering = answering
        self.prompt_type = prompt_type
        self.num_layers = min(num_layers, len(gnn.conv_layers))
        self.hid_dim = hid_dim
        self.device = device
        self.output_dim = output_dim
        self.mask_type = mask_type
        self.config = {
            "num_layers": self.num_layers,
            "hid_dim": hid_dim,
            "threshold": threshold,
            "remove_key_parts": remove_key_parts,
            "use_top_k": use_top_k,
            "k": k,
            "gate_hidden_size": gate_hidden_size,
            "output_dim": output_dim,
            "mask_type": mask_type,
            "prompt_type": prompt_type,
        }

        self.gnn.eval()
        for param in self.gnn.parameters():
            param.requires_grad = False

        if self.prompt is not None:
            self.prompt.eval()
            for param in self.prompt.parameters():
                param.requires_grad = False

        if self.answering is not None:
            self.answering.eval()
            for param in self.answering.parameters():
                param.requires_grad = False

        self.gates = nn.ModuleList()
        self.baselines = nn.ParameterList()

        gate_dims = [conv.in_channels for conv in gnn.conv_layers[: self.num_layers]]
        baseline_dims = [
            conv.out_channels * (conv.heads if hasattr(conv, "heads") else 1)
            for conv in gnn.conv_layers[: self.num_layers]
        ]

        ConcreteClass = SoftConcrete if self.mask_type == "soft" else HardConcrete

        for m_dim in gate_dims:
            gate_input_shape = [m_dim, m_dim]
            gate = nn.Sequential(
                MultipleInputsLayernormLinear(gate_input_shape, gate_hidden_size),
                nn.ReLU(),
                nn.Linear(gate_hidden_size, 1),
                Squeezer(),
                ConcreteClass(
                    threshold=threshold,
                    remove_key_parts=remove_key_parts,
                    use_top_k=use_top_k,
                    k=k,
                ),
            )
            self.gates.append(gate)

        for baseline_dim in baseline_dims:
            baseline = torch.FloatTensor(baseline_dim)
            stdv = 1.0 / math.sqrt(baseline_dim)
            baseline.uniform_(-stdv, stdv)
            baseline = nn.Parameter(baseline, requires_grad=True)
            self.baselines.append(baseline)

        self.disable_all_layers()

    def count_layers(self):
        return self.num_layers

    def disable_all_layers(self):
        for param in self.gates.parameters():
            param.requires_grad = False
        for param in self.baselines.parameters():
            param.requires_grad = False

    def enable_layer(self, layer_idx):
        print(f"Enabling layer {layer_idx} for training...")
        self.disable_all_layers()
        for param in self.gates[layer_idx].parameters():
            param.requires_grad = True
        self.baselines[layer_idx].requires_grad = True

    def forward_node_level(self, x, edge_index):
        """
        Forward pass for large-graph, node-level link prediction.
        Returns continuous edge weights in [0, 1] aligned with GraphSAGE behavior.
        """
        h_current = x
        edge_masks = []
        penalties = []

        for idx, conv in enumerate(self.gnn.conv_layers[: self.num_layers]):
            src_emb = h_current[edge_index[0]]
            tar_emb = h_current[edge_index[1]]

            gate = self.gates[idx]

            clipped_s_, penalty, soft_mask, _, _ = gate([src_emb, tar_emb])

            edge_masks.append(soft_mask)
            penalties.append(penalty)

            current_mask = clipped_s_.squeeze()

            if hasattr(conv, "lin_l"):
                h = conv(h_current, edge_index, edge_weight=current_mask)
            else:
                h = conv(h_current, edge_index, edge_attr=current_mask)

            removed_weight = 1 - clipped_s_
            removed_per_node = scatter(
                removed_weight,
                edge_index[1],
                dim=0,
                dim_size=h_current.size(0),
                reduce="sum",
            )
            h = h + (removed_per_node.unsqueeze(-1) * self.baselines[idx])

            h = self.gnn.batch_norms[idx](h)

            if idx == self.gnn.num_layer - 1:
                h = F.dropout(h, p=self.gnn.drop_ratio, training=self.training)
            else:
                h = act(h)
                h = F.dropout(h, p=self.gnn.drop_ratio, training=self.training)

            if self.gnn.residual and h.shape[-1] == h_current.shape[-1]:
                h = h + h_current

            h_current = h
            del src_emb, tar_emb, removed_weight, removed_per_node, current_mask

        return h_current, edge_masks, penalties

    def forward(self, batch):
        """
        Retain the original forward path for graph classification and standard explanations.
        """
        if self.prompt is not None:
            if self.prompt_type in ["GPF", "GPF-plus"]:
                x = self.prompt.add(batch.x)
                edge_index, batch_idx = batch.edge_index, batch.batch
                src_feature, tar_feature = batch.src_lm_feature, batch.tar_lm_feature
            else:
                x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
                src_feature, tar_feature = batch.src_lm_feature, batch.tar_lm_feature
        else:
            x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
            src_feature, tar_feature = batch.src_lm_feature, batch.tar_lm_feature

        src_lm_matrix = (
            batch.src_lm_matrix.to(self.device)
            if hasattr(batch, "src_lm_matrix")
            else None
        )
        tar_lm_matrix = (
            batch.tar_lm_matrix.to(self.device)
            if hasattr(batch, "tar_lm_matrix")
            else None
        )

        num_graphs = (
            batch.num_graphs
            if hasattr(batch, "num_graphs")
            else batch_idx.max().item() + 1
        )
        graph_indices = torch.arange(num_graphs, device=self.device)

        src_batch = (
            graph_indices.repeat_interleave(batch.src_lm_len.to(self.device))
            if hasattr(batch, "src_lm_len")
            else None
        )
        tar_batch = (
            graph_indices.repeat_interleave(batch.tar_lm_len.to(self.device))
            if hasattr(batch, "tar_lm_len")
            else None
        )

        x, edge_index, batch_idx = (
            x.to(self.device),
            edge_index.to(self.device),
            batch_idx.to(self.device),
        )
        if src_feature is not None:
            src_feature = src_feature.to(self.device)
        if tar_feature is not None:
            tar_feature = tar_feature.to(self.device)

        h_list = [x]
        edge_masks = []
        penalties = []

        for idx, conv in enumerate(self.gnn.conv_layers[: self.num_layers]):
            h_current = h_list[-1]
            src_emb = h_current[edge_index[0]]
            tar_emb = h_current[edge_index[1]]

            gate = self.gates[idx]
            if self.mask_type == "soft":
                clipped_s_, penalty, soft_mask, _, _ = gate([src_emb, tar_emb])
                mask_to_use = soft_mask
            else:
                clipped_s_, penalty, soft_mask, _ = gate([src_emb, tar_emb])
                mask_to_use = clipped_s_

            edge_masks.append(mask_to_use)
            penalties.append(penalty)

            current_edge_weight = mask_to_use.squeeze()
            h = conv(h_current, edge_index, edge_attr=current_edge_weight)
            if isinstance(h, tuple):
                h = h[0]

            removed_weight = 1 - mask_to_use
            removed_per_node = scatter(
                removed_weight,
                edge_index[1],
                dim=0,
                dim_size=h_current.size(0),
                reduce="sum",
            )
            baseline_contrib = removed_per_node.unsqueeze(-1) * self.baselines[idx]

            h = h + baseline_contrib
            h = act(h)
            h = F.dropout(h, self.gnn.drop_ratio, training=False)
            h_list.append(h)

        if self.gnn.JK == "last":
            node_emb = h_list[-1]
        elif self.gnn.JK == "sum":
            h_list = [h.unsqueeze(0) for h in h_list]
            node_emb = torch.sum(torch.cat(h_list[1:], dim=0), dim=0)[0]
        else:
            node_emb = h_list[-1]

        graph_emb = self.gnn.pool(node_emb, batch_idx.long())

        if self.answering is not None:
            answering_out = self.answering(
                graph_emb=graph_emb,
                src_lm_feature=src_feature,
                src_lm_matrix=src_lm_matrix,
                tar_lm_feature=tar_feature,
                tar_lm_matrix=tar_lm_matrix,
                src_batch=src_batch,
                tar_batch=tar_batch,
            )
            logits = (
                answering_out[0] if isinstance(answering_out, tuple) else answering_out
            )
        else:
            logits = graph_emb

        return logits, edge_masks, penalties

    def save_graphmask_model(self, path):
        if not os.path.exists(path):
            os.makedirs(path)
        with open(os.path.join(path, "config.pkl"), "wb") as f:
            pickle.dump(self.config, f)
        state_dict = {
            "gates": self.gates.state_dict(),
            "baselines": self.baselines.state_dict(),
        }
        torch.save(state_dict, os.path.join(path, "graphmask_model.pt"))
        print(f"GraphMASK model saved to {path}")

    def load_pretrained_graphmask(self, path, device):
        with open(os.path.join(path, "config.pkl"), "rb") as f:
            config = pickle.load(f)
        self.__init__(
            gnn=self.gnn,
            prompt=self.prompt,
            answering=self.answering,
            device=device,
            **config,
        )
        state_dict = torch.load(
            os.path.join(path, "graphmask_model.pt"), map_location=device
        )
        self.gates.load_state_dict(state_dict["gates"])
        self.baselines.load_state_dict(state_dict["baselines"])
        self.to(device)
        return self


class GraphMaskExplainerTrainer(BaseTask):
    def __init__(
        self,
        input_dim,
        output_dim=2,
        task_num=5,
        graphs_list=None,
        dataset_name="default",
        shot_num=10,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.task_type = "GraphMaskExplainerTrainer"
        self.dataset_name = dataset_name
        self.task_num = task_num
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.graphs_list = graphs_list
        self.shot_num = shot_num
        self.hid_dim = kwargs.get("hid_dim", 128)
        self.num_neg = kwargs.get("num_neg", 1)
        self.num_workers = kwargs.get("num_neg", 4)
        self.num_neighbors = [50, 35]
        self.model_save_dir = (
            f"./Experiment/models/{self.dataset_name}/GraphMaskExplainer"
        )
        os.makedirs(self.model_save_dir, exist_ok=True)

    def load_trained_model(self, task_id):
        save_path = f"./Experiment/models/{self.dataset_name}/{self.prompt_type}/task_{task_id}_model.pt"
        if not os.path.exists(save_path):
            raise FileNotFoundError(f"No model found at {save_path}")
        state_dict = torch.load(save_path, map_location=self.device)
        print(f"Full model loaded from {save_path}")
        return state_dict

    def generate_loader(self, training=True):
        """Use LinkNeighborLoader and keep only Exposure(0) -> Protein(1) links."""
        from prompt_graph.data.load4data import load4link_prediction_single_graph

        self.data, _, _, self.input_dim, self.output_dim = (
            load4link_prediction_single_graph(self.dataset_name)
        )

        mapping_path = f"./data/{self.dataset_name}/raw/{self.dataset_name}_mapping.txt"
        node_types = torch.zeros(self.data.num_nodes, dtype=torch.long)
        type_map = {"exposure": 0, "protein": 1, "disease": 2, "go": 3}
        with open(mapping_path, "r") as f:
            next(f)
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3 and parts[2] in type_map:
                    node_types[int(parts[1])] = type_map[parts[2]]
        self.data.node_type = node_types

        u, v = self.data.edge_index
        target_mask = (self.data.node_type[u] == 0) & (self.data.node_type[v] == 1)
        target_edges = self.data.edge_index[:, target_mask]

        print(f"Targeting {target_edges.size(1)} Exposure->Protein edges.")
        return LinkNeighborLoader(
            self.data,
            num_neighbors=self.num_neighbors,
            edge_label_index=target_edges,
            batch_size=1024,
            shuffle=training,
            num_workers=4,
        )

    def sample_type_aware_negatives(
        self, batch_node_types, pos_edge_index, num_neg, device
    ):
        """Perform type-constrained negative sampling."""
        u_idx, v_idx = pos_edge_index[0], pos_edge_index[1]
        target_types = batch_node_types[v_idx]
        neg_candidates = torch.zeros(
            (u_idx.size(0), num_neg), dtype=torch.long, device=device
        )
        unique_types = torch.unique(target_types)
        for t in unique_types:
            mask = target_types == t
            pool = (batch_node_types == t).nonzero(as_tuple=True)[0]
            if pool.numel() > 0:
                rand = torch.randint(
                    0, pool.numel(), (mask.sum(), num_neg), device=device
                )
                neg_candidates[mask] = pool[rand]
        return neg_candidates

    def train_graphmask(
        self,
        task_id,
        num_layers=None,
        threshold=0.5,
        epochs_per_layer=25,
        learning_rate=3e-4,
        allowance=0.01,
        min_penalty=0.05,
        penalty_scaling=1.0,
        init_alpha=0.55,
        mask_type="soft",
    ):
        loader = self.generate_loader(training=True)

        self.src_lm_input_dim = 512
        self.tar_lm_input_dim = 1024
        self.initialize_gnn()
        self.initialize_prompt()
        self.answering = FeatureFusion(
            hid_dim=self.hid_dim,
            src_lm_input_dim=self.src_lm_input_dim,
            tar_lm_input_dim=self.tar_lm_input_dim,
            output_dim=self.output_dim,
            unify_dim=128,
            num_heads=8,
        ).to(self.device)
        save_path = f"./Experiment/models/{self.dataset_name}/{self.prompt_type}/task_{task_id}_model.pt"
        checkpoint = torch.load(save_path, map_location=self.device)

        if hasattr(self, "graph_pred_linear"):
            self.graph_pred_linear.load_state_dict(checkpoint["graph_pred_linear"])

        num_layers = num_layers or len(self.gnn.conv_layers)
        explainer = GraphMASKExplainer(
            gnn=self.gnn,
            prompt=self.prompt,
            answering=self.answering,
            prompt_type=self.prompt_type,
            num_layers=num_layers,
            hid_dim=self.hid_dim,
            device=self.device,
            threshold=threshold,
            mask_type=mask_type,
        ).to(self.device)
        loss_fct = nn.MSELoss()

        for layer in reversed(range(explainer.num_layers)):
            explainer.enable_layer(layer)
            optimizer = torch.optim.Adam(
                list(explainer.gates[layer].parameters())
                + [explainer.baselines[layer]],
                lr=learning_rate,
            )
            lagrangian_opt = LagrangianOptimization(
                optimizer, self.device, init_alpha=init_alpha
            )

            print(f"\n>>> Training Layer {layer} ...")
            for epoch in range(epochs_per_layer):
                total_div, total_penalty = 0.0, 0.0
                total_orig_gt_loss, total_masked_gt_loss = 0.0, 0.0

                for batch in loader:
                    batch = batch.to(self.device)
                    pos_edges = batch.edge_label_index
                    if pos_edges.numel() == 0:
                        continue

                    with torch.no_grad():
                        z_orig = self.gnn(batch.x, batch.edge_index)
                        if hasattr(self, "graph_pred_linear"):
                            z_orig = self.graph_pred_linear(z_orig)
                        neg_idx = self.sample_type_aware_negatives(
                            batch.node_type, pos_edges, self.num_neg, self.device
                        )
                        orig_u = z_orig[pos_edges[0]]
                        orig_probs = torch.sigmoid(
                            torch.cat(
                                [
                                    (orig_u * z_orig[pos_edges[1]]).sum(
                                        -1, keepdim=True
                                    ),
                                    (orig_u.unsqueeze(1) * z_orig[neg_idx]).sum(-1),
                                ],
                                dim=1,
                            )
                        )

                    z_masked, edge_masks, penalties = explainer.forward_node_level(
                        batch.x, batch.edge_index
                    )
                    if hasattr(self, "graph_pred_linear"):
                        z_masked = self.graph_pred_linear(z_masked)
                    mask_u = z_masked[pos_edges[0]]
                    masked_probs = torch.sigmoid(
                        torch.cat(
                            [
                                (mask_u * z_masked[pos_edges[1]]).sum(-1, keepdim=True),
                                (mask_u.unsqueeze(1) * z_masked[neg_idx]).sum(-1),
                            ],
                            dim=1,
                        )
                    )

                    with torch.no_grad():
                        targets = torch.zeros_like(orig_probs)
                        targets[:, 0] = 1.0
                        total_orig_gt_loss += loss_fct(orig_probs, targets).item()
                        total_masked_gt_loss += loss_fct(
                            masked_probs.detach(), targets
                        ).item()

                    loss_pred = loss_fct(masked_probs, orig_probs.detach())
                    g_div = torch.relu(loss_pred - allowance).mean()
                    g_sparsity = torch.relu(min_penalty - penalties[layer]).mean()
                    alpha_p, lambda_p = lagrangian_opt.update(
                        penalties[layer] * penalty_scaling, g_div, g_sparsity
                    )

                    total_div += loss_pred.item()
                    total_penalty += penalties[layer].item()
                    del z_orig, z_masked, orig_probs, masked_probs

                num_batches = len(loader)
                avg_mask = edge_masks[layer].mean().item()
                kept_ratio = (edge_masks[layer] > threshold).float().mean().item() * 100

                print(
                    f"Layer {layer} | Epoch {epoch + 1} | "
                    f"Div(MSE): {total_div / num_batches:.4f} (Allow: {allowance}) | "
                    f"Penalty: {total_penalty / num_batches:.4f} (Min: {min_penalty}) | "
                    f"Alpha: {alpha_p:.4f} | Lambda: {lambda_p:.4f} | "
                    f"Avg Mask (SubG_0): {avg_mask:.4f} | Kept: {kept_ratio:.1f}%"
                )
                print(
                    f"        -> [GT Performance] Orig-GT Loss: {total_orig_gt_loss / num_batches:.4f} | Masked-GT Loss: {total_masked_gt_loss / num_batches:.4f}"
                )

        explainer.save_graphmask_model(
            os.path.join(self.model_save_dir, f"task_{task_id}")
        )
        return explainer, None

    def explain_with_graphmask(self, task_id, save_path, external_graphs=None):
        """
        Generate GraphMASK explanations.
        Use forward_node_level to match the training-time forward path.
        """
        target_graphs = (
            external_graphs if external_graphs is not None else self.graphs_list
        )

        if target_graphs is None:
            print("Error: No graphs provided for explanation.")
            return

        if external_graphs is not None:
            print("Detected external graphs. Using preprocess_features_test...")
            processed_graphs, src_in, tar_in, src_lm_in, tar_lm_in = (
                preprocess_features_test(self, target_graphs)
            )
        else:
            processed_graphs, src_in, tar_in, src_lm_in, tar_lm_in = (
                preprocess_features(self, target_graphs)
            )

        self.src_lm_input_dim = src_lm_in
        self.tar_lm_input_dim = tar_lm_in

        self.initialize_gnn()
        self.initialize_prompt()

        full_state = self.load_trained_model(task_id)

        if (
            self.prompt is not None
            and "prompt" in full_state
            and full_state["prompt"] is not None
        ):
            self.prompt.load_state_dict(full_state["prompt"])

        explainer_save_path = os.path.join(self.model_save_dir, f"task_{task_id}")
        explainer = GraphMASKExplainer(
            gnn=self.gnn,
            prompt=self.prompt,
            answering=None,
            prompt_type=self.prompt_type,
            num_layers=len(self.gnn.conv_layers),
            hid_dim=self.hid_dim,
            device=self.device,
            output_dim=self.output_dim,
        ).to(self.device)

        explainer.load_pretrained_graphmask(explainer_save_path, self.device)
        explainer.eval()

        os.makedirs(save_path, exist_ok=True)

        for graph in tqdm(processed_graphs, desc="Generating Explanations"):
            graph = graph.to(self.device)

            with torch.no_grad():
                node_emb, edge_masks, _ = explainer.forward_node_level(
                    graph.x, graph.edge_index
                )

            index_value = (
                graph.saved_index.item()
                if isinstance(getattr(graph, "saved_index", 0), torch.Tensor)
                else getattr(graph, "saved_index", 0)
            )

            result = {
                "index": index_value,
                "y": graph.y.item() if isinstance(graph.y, torch.Tensor) else graph.y,
                "edge_index": graph.edge_index.cpu().numpy(),
                "edge_masks": [mask.squeeze().cpu().numpy() for mask in edge_masks],
                "original_indices": graph.original_indices.cpu().numpy()
                if hasattr(graph, "original_indices")
                else None,
                "src_node_idx": graph.src_node_idx.cpu().numpy()
                if hasattr(graph, "src_node_idx")
                else None,
                "tar_node_idx": graph.tar_node_idx.cpu().numpy()
                if hasattr(graph, "tar_node_idx")
                else None,
            }

            graph_save_path = os.path.join(save_path, f"graph_{index_value}.pkl")
            with open(graph_save_path, "wb") as f:
                pickle.dump(result, f)

        print(f"Finished. Explanations saved to {save_path}")

    def run(self):
        for task_id in range(1, self.task_num + 1):
            print(f"\nTraining GraphMASK explainer for task {task_id}...")

            explainer, _ = self.train_graphmask(
                task_id=task_id,
                epochs_per_layer=10,
                allowance=0.1,
                penalty_scaling=1,
                init_alpha=0.5,
                min_penalty=0,
                learning_rate=3e-4,
            )

            print(f"\nGenerating explanations for task {task_id}...")
            explanation_save_path = f"./Experiment/explanations/{self.dataset_name}/GraphMaskExplainer/task_{task_id}"

            print(f"Explanations for task {task_id} saved to {explanation_save_path}")

    def visualize_explanation(
        self,
        task_id,
        chem,
        pro,
        threshold=0.5,
        layer_select="first",
        alpha=0.3,
        max_path_length=5,
        layout_type="layered",
    ):
        """
        Export explanation tables without generating images:
        1. Include is_source and is_target flags in the node table.
        2. Preserve every layer_n_weight value.
        3. Use vectorized processing with validated variable definitions and lengths.
        """
        overall_start = time.time()

        explanation_dir = f"./Experiment/explanations/{self.dataset_name}/GraphMaskExplainer/task_{task_id}"
        csv_save_dir = f"./Experiment/explanations_data/{self.dataset_name}/GraphMaskExplainer/task_{task_id}"

        mapping_path = (
            f"./data/{self.dataset_name}/raw/{self.dataset_name}_mapping.txt"
        )
        biolink_edges_path = (
            f"./data/{self.dataset_name}/raw/{self.dataset_name}_edges.tsv"
        )

        os.makedirs(csv_save_dir, exist_ok=True)

        retrieval_file = os.path.join(explanation_dir, "retrieval.csv")
        if not os.path.exists(retrieval_file):
            data = []
            for file in os.listdir(explanation_dir):
                if file.endswith(".pkl"):
                    with open(os.path.join(explanation_dir, file), "rb") as f:
                        graph_data = pickle.load(f)
                    idx_val = graph_data["index"]
                    s_i = (
                        graph_data["src_node_idx"][0]
                        if isinstance(graph_data["src_node_idx"], np.ndarray)
                        else graph_data["src_node_idx"]
                    )
                    t_i = (
                        graph_data["tar_node_idx"][0]
                        if isinstance(graph_data["tar_node_idx"], np.ndarray)
                        else graph_data["tar_node_idx"]
                    )
                    orig_idxs = graph_data["original_indices"]
                    src_orig = orig_idxs[s_i] if s_i != -1 else -1
                    tar_orig = orig_idxs[t_i] if t_i != -1 else -1
                    data.append([idx_val, src_orig, tar_orig])
            df_retrieval = pd.DataFrame(
                data, columns=["index_value", "src_original", "tar_original"]
            )
            df_retrieval.to_csv(retrieval_file, index=False)
        else:
            df_retrieval = pd.read_csv(retrieval_file)
        mapping_df = pd.read_csv(mapping_path, sep="\t")
        mapping_df["id"] = mapping_df["id"].astype(str)
        mapping_exploded = mapping_df.assign(
            id=mapping_df["id"].str.split("^")
        ).explode("id")
        mapping_exploded["id"] = mapping_exploded["id"].str.strip()

        first_label_map = (
            mapping_df.set_index("encoding")["id"].str.split("^").str[0].to_dict()
        )
        type_map = mapping_df.set_index("encoding")["type"].to_dict()
        try:
            chem_enc = mapping_exploded[mapping_exploded["id"] == chem][
                "encoding"
            ].iloc[0]
            pro_enc = mapping_exploded[mapping_exploded["id"] == pro]["encoding"].iloc[
                0
            ]
        except IndexError:
            raise ValueError(f"ID {chem} or {pro} was not found in the mapping table")

        match_row = df_retrieval[
            (df_retrieval["src_original"] == chem_enc)
            & (df_retrieval["tar_original"] == pro_enc)
        ]
        if match_row.empty:
            raise ValueError(f"No graph data matched: {chem} -> {pro}")

        pickle_idx = match_row["index_value"].values[0]
        with open(os.path.join(explanation_dir, f"graph_{pickle_idx}.pkl"), "rb") as f:
            graph_data = pickle.load(f)
        src_l_idx = (
            graph_data["src_node_idx"][0]
            if isinstance(graph_data["src_node_idx"], np.ndarray)
            else graph_data["src_node_idx"]
        )
        tar_l_idx = (
            graph_data["tar_node_idx"][0]
            if isinstance(graph_data["tar_node_idx"], np.ndarray)
            else graph_data["tar_node_idx"]
        )

        edge_index = graph_data["edge_index"]
        edge_masks = [
            m.detach().cpu().numpy().copy()
            if hasattr(m, "detach")
            else np.array(m).copy()
            for m in graph_data["edge_masks"]
        ]

        if layer_select == "first":
            selected_mask = edge_masks[0]
        elif layer_select == "last":
            selected_mask = edge_masks[-1]
        elif layer_select == "mean":
            selected_mask = np.mean(edge_masks, axis=0)
        elif layer_select == "any":
            selected_mask = np.max(edge_masks, axis=0)
        elif layer_select == "both":
            selected_mask = np.min(edge_masks, axis=0)
        else:
            selected_mask = edge_masks[0]

        edges_df = pd.DataFrame(
            {
                "src_idx": edge_index[0],
                "tar_idx": edge_index[1],
                "mask_value": selected_mask,
            }
        )

        for i, m in enumerate(edge_masks):
            edges_df[f"layer_{i}_weight"] = m

        edges_df = edges_df[edges_df["src_idx"] != edges_df["tar_idx"]].copy()

        orig_idxs = graph_data["original_indices"]
        nodes_info = pd.DataFrame(
            {"local_idx": range(len(orig_idxs)), "encoding": orig_idxs}
        )

        edges_df = (
            pd.merge(
                edges_df,
                nodes_info,
                left_on="src_idx",
                right_on="local_idx",
                how="left",
            )
            .rename(columns={"encoding": "src_enc"})
            .drop(columns="local_idx")
        )
        edges_df = (
            pd.merge(
                edges_df,
                nodes_info,
                left_on="tar_idx",
                right_on="local_idx",
                how="left",
            )
            .rename(columns={"encoding": "tar_enc"})
            .drop(columns="local_idx")
        )

        map_lookup = mapping_exploded.drop_duplicates("encoding").set_index("encoding")[
            "node_index"
        ]
        edges_df["s_db_idx"] = edges_df["src_enc"].map(map_lookup)
        edges_df["t_db_idx"] = edges_df["tar_enc"].map(map_lookup)

        biolink_db = pd.read_csv(biolink_edges_path, sep="\t")
        db_keys = np.sort(biolink_db[["x_index", "y_index"]].values.astype(str), axis=1)
        biolink_db["edge_key"] = [tuple(x) for x in db_keys]
        biolink_db = biolink_db.drop_duplicates("edge_key")[
            ["edge_key", "source", "remarks", "relation"]
        ]

        edges_df["edge_key"] = None
        mask_match = edges_df["s_db_idx"].notna() & edges_df["t_db_idx"].notna()
        if mask_match.any():
            sub_indices = np.sort(
                edges_df.loc[mask_match, ["s_db_idx", "t_db_idx"]].values.astype(str),
                axis=1,
            )
            edges_df.loc[mask_match, "edge_key"] = pd.Series(
                [tuple(x) for x in sub_indices], index=edges_df.index[mask_match]
            )

        edges_df = pd.merge(edges_df, biolink_db, on="edge_key", how="left")
        edges_df["is_virtual"] = edges_df["relation"].isna()
        edges_df["relation"] = edges_df["relation"].fillna("virtual")
        edges_df["is_important"] = edges_df["mask_value"] > threshold
        edges_path = os.path.join(csv_save_dir, f"edges_{chem}_{pro}.csv")
        edges_df.to_csv(edges_path, index=False)

        nodes_info["label"] = nodes_info["encoding"].map(first_label_map)
        nodes_info["type"] = nodes_info["encoding"].map(type_map)
        nodes_info["is_source"] = nodes_info["local_idx"] == src_l_idx
        nodes_info["is_target"] = nodes_info["local_idx"] == tar_l_idx
        nodes_path = os.path.join(csv_save_dir, f"nodes_{chem}_{pro}.csv")
        nodes_info.to_csv(nodes_path, index=False)
        print(f"\nTask completion report: {chem} -> {pro}")
        print(f"   [*] Total time: {time.time() - overall_start:.4f}s")
        return {
            "edges": edges_path,
            "nodes": nodes_path,
            "retrieval": retrieval_file,
        }

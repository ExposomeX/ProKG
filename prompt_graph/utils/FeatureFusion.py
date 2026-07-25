import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch


class FeatureFusion(nn.Module):
    def __init__(
        self,
        hid_dim,
        src_lm_input_dim,
        tar_lm_input_dim,
        output_dim,
        unify_dim=None,
        num_heads=8,
        residual_alpha=0.1,
    ):
        """
        Args:
        hid_dim: GNN output dimension for graph features.
        src_lm_input_dim: Source language-model dimension, such as Uni-Mol's 512.
        tar_lm_input_dim: Target language-model dimension, such as ESM's 1024.
        output_dim: Final classification or regression output dimension.
        unify_dim: Shared projection dimension; defaults to hid_dim.
        residual_alpha: Residual coefficient used by the gating mechanism.
        """
        super(FeatureFusion, self).__init__()

        self.hid_dim = hid_dim
        self.src_lm_input_dim = src_lm_input_dim
        self.tar_lm_input_dim = tar_lm_input_dim
        self.output_dim = output_dim
        self.residual_alpha = residual_alpha
        self.num_heads = num_heads

        self.unify_dim = unify_dim if unify_dim is not None else hid_dim

        def build_projection(input_dim, target_dim):
            return nn.Sequential(
                nn.Linear(input_dim, target_dim * 2),
                nn.BatchNorm1d(target_dim * 2),
                nn.PReLU(),
                nn.Linear(target_dim * 2, target_dim),
                nn.BatchNorm1d(target_dim),
                nn.PReLU(),
            )

        self.c_g_unit = build_projection(self.src_lm_input_dim, self.unify_dim)
        self.c_m_unit = build_projection(self.src_lm_input_dim, self.unify_dim)
        self.p_g_unit = build_projection(self.tar_lm_input_dim, self.unify_dim)
        self.p_m_unit = build_projection(self.tar_lm_input_dim, self.unify_dim)

        self.graph_projector = nn.Sequential(
            nn.Linear(self.hid_dim, self.unify_dim),
            nn.BatchNorm1d(self.unify_dim),
            nn.PReLU(),
        )

        self.cross_attn_c2p = nn.MultiheadAttention(
            embed_dim=self.unify_dim, num_heads=num_heads, batch_first=True, dropout=0.1
        )
        self.cross_attn_p2c = nn.MultiheadAttention(
            embed_dim=self.unify_dim, num_heads=num_heads, batch_first=True, dropout=0.1
        )

        self.norm_c = nn.LayerNorm(self.unify_dim)
        self.norm_p = nn.LayerNorm(self.unify_dim)

        self.gate_linear = nn.Sequential(
            nn.Linear(self.unify_dim * 3, self.unify_dim),
            nn.ReLU(),
            nn.Linear(self.unify_dim, self.unify_dim * 3),
        )

        fusion_input_dim = self.unify_dim * 5

        self.mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_input_dim * 2),
            nn.BatchNorm1d(fusion_input_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_input_dim * 2, self.unify_dim),
            nn.BatchNorm1d(self.unify_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.unify_dim, output_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        graph_emb,
        src_lm_feature,
        src_lm_matrix,
        tar_lm_feature,
        tar_lm_matrix,
        src_batch,
        tar_batch,
        need_weights=False,
        average_attn_weights=False,
        return_embed=False,
    ):
        """
        Args:
        ... (input features are described above) ...
        need_weights (bool): Whether to compute and return attention weights. Defaults to False.
        average_attn_weights (bool): Whether to average multi-head attention weights. Defaults to False.
        return_embed (bool): Whether to return the final fused 5d embedding. Defaults to False.

        Returns:
        Return a tensor or tuple according to return_embed and need_weights.
        """

        if src_lm_feature.dim() == 3:
            src_lm_feature = src_lm_feature.squeeze(1)
        if tar_lm_feature.dim() == 3:
            tar_lm_feature = tar_lm_feature.squeeze(1)

        c_g = self.c_g_unit(src_lm_feature)
        p_g = self.p_g_unit(tar_lm_feature)
        c_m_flat = self.c_m_unit(src_lm_matrix)
        p_m_flat = self.p_m_unit(tar_lm_matrix)
        g_emb = self.graph_projector(graph_emb)

        c_m, c_mask = to_dense_batch(c_m_flat, src_batch)
        p_m, p_mask = to_dense_batch(p_m_flat, tar_batch)

        bs = c_g.size(0)
        device = c_g.device

        seq_c = torch.cat([c_g.unsqueeze(1), c_m], dim=1)
        valid_c = torch.ones(bs, 1, dtype=torch.bool, device=device)
        mask_c_full = torch.cat([valid_c, c_mask], dim=1)

        seq_p = torch.cat([p_g.unsqueeze(1), p_m], dim=1)
        valid_p = torch.ones(bs, 1, dtype=torch.bool, device=device)
        mask_p_full = torch.cat([valid_p, p_mask], dim=1)

        c_attn_out, c_attn_weights = self.cross_attn_c2p(
            query=seq_c,
            key=seq_p,
            value=seq_p,
            key_padding_mask=~mask_p_full,
            need_weights=need_weights,
            average_attn_weights=average_attn_weights,
        )
        seq_c_new = self.norm_c(seq_c + c_attn_out)

        p_attn_out, p_attn_weights = self.cross_attn_p2c(
            query=seq_p,
            key=seq_c,
            value=seq_c,
            key_padding_mask=~mask_c_full,
            need_weights=need_weights,
            average_attn_weights=average_attn_weights,
        )
        seq_p_new = self.norm_p(seq_p + p_attn_out)

        c_g_inter = seq_c_new[:, 0, :]
        p_g_inter = seq_p_new[:, 0, :]

        c_locals = seq_c_new[:, 1:, :]
        p_locals = seq_p_new[:, 1:, :]

        c_mask_float = c_mask.unsqueeze(-1).float()
        p_mask_float = p_mask.unsqueeze(-1).float()

        c_pool = (c_locals * c_mask_float).sum(dim=1) / (c_mask_float.sum(dim=1) + 1e-9)
        p_pool = (p_locals * p_mask_float).sum(dim=1) / (p_mask_float.sum(dim=1) + 1e-9)

        concat_feature_gate = torch.cat([g_emb, c_g_inter, p_g_inter], dim=1)
        gate = self.gate_linear(concat_feature_gate)
        gate = gate.view(-1, 3, self.unify_dim)
        gate = 0.2 + 0.8 * torch.sigmoid(gate)

        gate_graph = gate[:, 0, :]
        gate_src = gate[:, 1, :]
        gate_tar = gate[:, 2, :]

        gated_graph = g_emb * gate_graph + self.residual_alpha * g_emb
        gated_src = c_g_inter * gate_src + self.residual_alpha * c_g_inter
        gated_tar = p_g_inter * gate_tar + self.residual_alpha * g_emb

        fused_feature = torch.cat(
            [gated_graph, gated_src, gated_tar, c_pool, p_pool], dim=1
        )

        output = self.mlp(fused_feature)

        returns = {"output": output}
        if return_embed:
            returns["embed"] = fused_feature
        if need_weights:
            returns["c_weights"] = c_attn_weights
            returns["p_weights"] = p_attn_weights

        if len(returns) == 1:
            return returns["output"]
        else:
            res_tuple = [returns["output"]]
            if return_embed:
                res_tuple.append(returns["embed"])
            if need_weights:
                res_tuple.extend([returns["c_weights"], returns["p_weights"]])
            return tuple(res_tuple)

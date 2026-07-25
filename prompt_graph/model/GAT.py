import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)

from prompt_graph.utils import act


class GAT(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hid_dim=None,
        out_dim=None,
        num_layer=3,
        JK="last",
        drop_ratio=0.0,
        pool="mean",
        heads=4,
        concat=True,
        residual=True,
    ):
        super().__init__()
        """
    GAT model with edge weights, batch normalization, and residual connections.
        """
        if hid_dim is None:
            hid_dim = int(0.618 * input_dim)
        if out_dim is None:
            out_dim = hid_dim

        if num_layer < 2:
            raise ValueError(f"num_layer must be at least 2, but received {num_layer}")

        self.heads = heads
        self.concat = concat
        self.residual = residual
        self.JK = JK
        self.drop_ratio = drop_ratio
        self.num_layer = num_layer

        self.conv_layers = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()

        curr_out_dim = hid_dim * heads if concat else hid_dim
        self.conv_layers.append(
            GATConv(input_dim, hid_dim, heads=heads, concat=concat, dropout=drop_ratio)
        )
        self.batch_norms.append(nn.BatchNorm1d(curr_out_dim))

        for _ in range(num_layer - 2):
            in_channels = curr_out_dim

            self.conv_layers.append(
                GATConv(
                    in_channels, hid_dim, heads=heads, concat=concat, dropout=drop_ratio
                )
            )
            self.batch_norms.append(nn.BatchNorm1d(curr_out_dim))

        in_channels = curr_out_dim
        self.conv_layers.append(
            GATConv(in_channels, out_dim, heads=1, concat=False, dropout=drop_ratio)
        )
        self.batch_norms.append(nn.BatchNorm1d(out_dim))

        if pool == "sum":
            self.pool = global_add_pool
        elif pool == "mean":
            self.pool = global_mean_pool
        elif pool == "max":
            self.pool = global_max_pool
        else:
            raise ValueError(f"Unsupported pooling method: {pool}")

    def forward(
        self, x, edge_index, batch=None, edge_weight=None, prompt=None, prompt_type=None
    ):
        h_list = [x]

        for i, conv in enumerate(self.conv_layers[:-1]):
            x_in = x

            x = conv(x, edge_index, edge_attr=edge_weight)

            x = self.batch_norms[i](x)

            x = act(x)

            x = F.dropout(x, p=self.drop_ratio, training=self.training)

            if self.residual and x_in.shape == x.shape:
                x = x + x_in

            h_list.append(x)

        x_in = x
        last_idx = len(self.conv_layers) - 1

        x = self.conv_layers[-1](x, edge_index, edge_attr=edge_weight)
        x = self.batch_norms[last_idx](x)

        x = F.dropout(x, p=self.drop_ratio, training=self.training)

        if self.residual and x_in.shape == x.shape:
            x = x + x_in

        h_list.append(x)

        if self.JK == "last":
            node_emb = h_list[-1]
        elif self.JK == "sum":
            node_emb = sum(h_list[1:])
        else:
            raise NotImplementedError(f"JK mode {self.JK} is not implemented")

        if batch is None:
            return node_emb

        graph_emb = self.pool(node_emb, batch.long())
        return graph_emb

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)

    def decode_all(self, z):
        prob_adj = z @ z.t()
        return (prob_adj > 0).nonzero(as_tuple=False).t()

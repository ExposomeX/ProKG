import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    Linear,
    MessagePassing,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)

from prompt_graph.utils import act


class WeightedSAGEConv(MessagePassing):
    """
    Custom SAGEConv implementation built directly on MessagePassing
    with full edge-weight support.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        aggr="mean",
        normalize=False,
        root_weight=True,
        **kwargs,
    ):
        super().__init__(aggr=aggr, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalize = normalize
        self.root_weight = root_weight

        self.lin_l = Linear(in_channels, out_channels, bias=True)
        if self.root_weight:
            self.lin_r = Linear(in_channels, out_channels, bias=False)
        else:
            self.register_parameter("lin_r", None)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin_l.reset_parameters()
        if self.lin_r is not None:
            self.lin_r.reset_parameters()

    def forward(self, x, edge_index, edge_weight=None, size=None):
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight, size=size)
        out = self.lin_l(out)
        x_r = x[1] if isinstance(x, tuple) else x
        if self.root_weight and x_r is not None:
            out += self.lin_r(x_r)
        if self.normalize:
            out = F.normalize(out, p=2.0, dim=-1)
        return out

    def message(self, x_j, edge_weight):
        if edge_weight is None:
            return x_j
        else:
            return edge_weight.view(-1, 1) * x_j


class GraphSAGE(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hid_dim=None,
        out_dim=None,
        num_layer=3,
        JK="last",
        drop_ratio=0.0,
        pool="mean",
        residual=True,
    ):
        super().__init__()

        if hid_dim is None:
            hid_dim = int(0.618 * input_dim)
        if out_dim is None:
            out_dim = hid_dim

        if num_layer < 2:
            raise ValueError(f"GNN layer_num should >=2 but got {num_layer}")

        self.JK = JK
        self.drop_ratio = drop_ratio
        self.residual = residual
        self.num_layer = num_layer

        self.conv_layers = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()

        self.conv_layers.append(WeightedSAGEConv(input_dim, hid_dim))
        self.batch_norms.append(nn.BatchNorm1d(hid_dim))

        for _ in range(num_layer - 2):
            self.conv_layers.append(WeightedSAGEConv(hid_dim, hid_dim))
            self.batch_norms.append(nn.BatchNorm1d(hid_dim))

        self.conv_layers.append(WeightedSAGEConv(hid_dim, out_dim))
        self.batch_norms.append(nn.BatchNorm1d(out_dim))

        if pool == "sum":
            self.pool = global_add_pool
        elif pool == "mean":
            self.pool = global_mean_pool
        elif pool == "max":
            self.pool = global_max_pool
        else:
            raise ValueError(f"Unsupported pooling type: {pool}")

    def forward(
        self, x, edge_index, batch=None, edge_weight=None, prompt=None, prompt_type=None
    ):
        x = x.float()
        h_list = [x]

        for i, conv in enumerate(self.conv_layers):
            x_in = h_list[-1]

            x = conv(x_in, edge_index, edge_weight=edge_weight)

            x = self.batch_norms[i](x)

            if i == self.num_layer - 1:
                x = F.dropout(x, p=self.drop_ratio, training=self.training)
            else:
                x = act(x)
                x = F.dropout(x, p=self.drop_ratio, training=self.training)

            if self.residual:
                if x.shape[-1] == x_in.shape[-1]:
                    x = x + x_in

            h_list.append(x)

        if self.JK == "last":
            node_emb = h_list[-1]
        elif self.JK == "sum":
            node_emb = sum(h_list[1:])
        else:
            raise NotImplementedError(f"JK={self.JK} not implemented yet")

        if batch is None:
            return node_emb

        graph_emb = self.pool(node_emb, batch.long())
        return graph_emb

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)

    def decode_all(self, z):
        prob_adj = z @ z.t()
        return (prob_adj > 0).nonzero(as_tuple=False).t()

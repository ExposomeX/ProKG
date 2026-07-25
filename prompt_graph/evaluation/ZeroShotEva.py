import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)


def ZeroShotEva(loader, gnn, device):
    """
    Zero-Shot Evaluation Function

    Returns:
        acc, f1, roc, prc: Evaluation metrics.
        all_probs, all_labels: Predicted probabilities and labels.
        final_src_ids, final_tar_ids: Original graph node IDs from graph.original_indices.
        final_src_embs, final_tar_embs: Model-produced node features extracted from z.
    """
    gnn.eval()

    all_probs = []
    all_labels = []

    all_src_ids = []
    all_tar_ids = []

    all_src_embs = []
    all_tar_embs = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            edge_weight = getattr(batch, "edge_weight", None)
            z = gnn(x=batch.x, edge_index=batch.edge_index, edge_weight=edge_weight)

            if hasattr(batch, "src_node_idx") and hasattr(batch, "tar_node_idx"):
                node_offsets = batch.ptr[:-1]

                src_global_idx = batch.src_node_idx.flatten() + node_offsets
                tar_global_idx = batch.tar_node_idx.flatten() + node_offsets

                edge_label_index = torch.stack([src_global_idx, tar_global_idx], dim=0)

                cur_src_embs = z[src_global_idx]
                cur_tar_embs = z[tar_global_idx]

                if hasattr(batch, "original_indices"):
                    cur_src_ids = batch.original_indices[src_global_idx]
                    cur_tar_ids = batch.original_indices[tar_global_idx]
                else:
                    cur_src_ids = torch.full_like(src_global_idx, -1)
                    cur_tar_ids = torch.full_like(tar_global_idx, -1)

                all_src_embs.append(cur_src_embs.cpu())
                all_tar_embs.append(cur_tar_embs.cpu())
                all_src_ids.append(cur_src_ids.cpu())
                all_tar_ids.append(cur_tar_ids.cpu())

            else:
                edge_label_index = getattr(batch, "edge_label_index", None)
                if edge_label_index is None:
                    continue

            scores = gnn.decode(z, edge_label_index)
            prob = torch.sigmoid(scores)

            all_probs.append(prob.cpu())
            all_labels.append(batch.y.cpu())

    if len(all_probs) > 0:
        all_probs = torch.cat(all_probs).numpy()
        all_labels = torch.cat(all_labels).numpy()

        if len(all_src_ids) > 0:
            final_src_ids = torch.cat(all_src_ids).numpy()
            final_tar_ids = torch.cat(all_tar_ids).numpy()
            final_src_embs = torch.cat(all_src_embs).numpy()
            final_tar_embs = torch.cat(all_tar_embs).numpy()
        else:
            final_src_ids = np.array([])
            final_tar_ids = np.array([])
            final_src_embs = np.array([])
            final_tar_embs = np.array([])
    else:
        empty = np.array([])
        return 0.0, 0.0, 0.0, 0.0, empty, empty, empty, empty, empty, empty

    preds = (all_probs > 0.5).astype(int)

    try:
        if len(np.unique(all_labels)) > 1:
            roc = roc_auc_score(all_labels, all_probs)
            prc = average_precision_score(all_labels, all_probs)
        else:
            roc, prc = 0.5, 0.0
    except Exception:
        roc, prc = 0.5, 0.0

    acc = accuracy_score(all_labels, preds)
    f1 = f1_score(all_labels, preds, average="macro", zero_division=0)

    return (
        acc,
        f1,
        roc,
        prc,
        all_probs,
        all_labels,
        final_src_ids,
        final_tar_ids,
        final_src_embs,
        final_tar_embs,
    )

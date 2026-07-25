import numpy as np
import torch
import torch.nn.functional as F
import torchmetrics
from torchmetrics.functional.classification import (
    binary_accuracy,
    binary_auroc,
    binary_average_precision,
    binary_f1_score,
)
from tqdm import tqdm

from prompt_graph.utils import edl_mse_loss


def GNNLinkEva(loader, gnn, answering, device, epoch=None, total_epochs=100):
    """
    Evaluate GNN link prediction with evidential deep learning (EDL).
    Epoch information controls EDL loss annealing, and uncertainty is returned.
    """
    gnn.eval()
    if answering is not None:
        answering.eval()

    losses = []
    all_indices = []
    all_probs = []
    all_preds = []
    all_labels = []
    all_uncertainties = []

    num_classes = 2

    if epoch is None:
        epoch = total_epochs

    with torch.no_grad():
        for batch_id, batch in enumerate(tqdm(loader, disable=True)):
            batch = batch.to(device)
            batch_idx = torch.arange(batch.num_graphs, device=device)
            src_batch = batch_idx.repeat_interleave(batch.src_lm_len)
            tar_batch = batch_idx.repeat_interleave(batch.tar_lm_len)
            indices = batch.index.cpu().numpy()

            out = gnn(batch.x, batch.edge_index, batch.batch)
            if answering:
                out = answering(
                    graph_emb=out,
                    src_lm_feature=batch.src_lm_feature,
                    src_lm_matrix=batch.src_lm_matrix,
                    tar_lm_feature=batch.tar_lm_feature,
                    tar_lm_matrix=batch.tar_lm_matrix,
                    src_batch=src_batch,
                    tar_batch=tar_batch,
                )

            logits = out.squeeze()
            if logits.dim() == 1 or logits.shape[-1] != 2:
                raise ValueError(
                    f"EDL evaluation requires output shape [batch, 2], but received {logits.shape}"
                )

            evidence = F.softplus(logits)
            alpha = evidence + 1

            S = torch.sum(alpha, dim=1, keepdim=True)

            probs_distribution = alpha / S
            probs = probs_distribution[:, 1]

            uncertainty = num_classes / S

            preds = torch.argmax(probs_distribution, dim=1).long()

            y_gt = batch.y.long().view(-1)
            y_one_hot = F.one_hot(y_gt, num_classes).float()

            loss = edl_mse_loss(
                func=F.softplus,
                y=y_one_hot,
                alpha=alpha,
                epoch=epoch,
                total_epochs=total_epochs,
                num_classes=num_classes,
                device=device,
            )

            losses.append(loss.detach())
            all_indices.append(indices)
            all_probs.append(probs.detach().cpu())
            all_preds.append(preds.detach().cpu())
            all_labels.append(batch.y.detach().cpu())
            all_uncertainties.append(uncertainty.squeeze().detach().cpu())

    all_indices = np.concatenate(all_indices)
    all_probs = torch.cat(all_probs)
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_uncertainties = torch.cat(all_uncertainties)

    avg_loss = torch.mean(torch.stack(losses)).item()

    acc = binary_accuracy(all_preds, all_labels)
    f1 = binary_f1_score(all_preds, all_labels)
    auroc = binary_auroc(all_probs, all_labels)
    auprc = binary_average_precision(all_probs, all_labels)

    return (
        acc.item(),
        f1.item(),
        auroc.item(),
        auprc.item(),
        all_indices,
        all_probs.numpy(),
        all_preds.numpy(),
        all_labels.numpy(),
        avg_loss,
        all_uncertainties.numpy(),
    )


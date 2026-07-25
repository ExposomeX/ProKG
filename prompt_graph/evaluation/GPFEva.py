import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.functional.classification import (
    binary_accuracy,
    binary_auroc,
    binary_average_precision,
    binary_f1_score,
)
from tqdm import tqdm

from prompt_graph.utils import edl_mse_loss


def GPFEva(
    loader,
    gnn,
    prompt,
    answering,
    device,
    epoch=None,
    total_epochs=100,
    return_embed=False,
):
    """
    Evaluate predictions using evidential deep learning (EDL).
    Physical node offsets recover distinct source-drug and target-protein IDs.
    """
    gnn.eval()
    prompt.eval()
    if answering:
        answering.eval()

    losses = []
    all_indices = []
    all_probs = []
    all_preds = []
    all_labels = []
    all_uncertainties = []

    all_src_ids = []
    all_tar_ids = []
    all_embeddings = []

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

            assert batch.y.dtype == torch.long, (
                f"Expected integer labels, got {batch.y.dtype}"
            )

            if hasattr(prompt, "add"):
                batch.x = prompt.add(batch.x)
                out = gnn(batch.x, batch.edge_index, batch.batch)
            else:
                p_batch = prompt(batch)
                out = gnn(p_batch.x, p_batch.edge_index, p_batch.batch)

            if answering:
                final_output = answering(
                    graph_emb=out,
                    src_lm_feature=batch.src_lm_feature,
                    src_lm_matrix=batch.src_lm_matrix,
                    tar_lm_feature=batch.tar_lm_feature,
                    tar_lm_matrix=batch.tar_lm_matrix,
                    src_batch=src_batch,
                    tar_batch=tar_batch,
                    return_embed=return_embed,
                )

                if isinstance(final_output, tuple):
                    if return_embed:
                        current_embed = final_output[1]
                        final_output = final_output[0]
                    else:
                        final_output = final_output[0]
                        current_embed = None
                else:
                    current_embed = None
            else:
                final_output = out
                current_embed = None

            logits = final_output.view(-1, num_classes)

            if return_embed:
                if hasattr(batch, "original_indices"):
                    node_offsets = batch.ptr[:-1]

                    src_global_idx = batch.src_node_idx.flatten() + node_offsets
                    tar_global_idx = batch.tar_node_idx.flatten() + node_offsets

                    cur_src_ids = batch.original_indices[src_global_idx].cpu().numpy()
                    cur_tar_ids = batch.original_indices[tar_global_idx].cpu().numpy()
                else:
                    cur_src_ids = batch.index.cpu().numpy()
                    cur_tar_ids = (batch.index + 1000000).cpu().numpy()

                all_src_ids.append(cur_src_ids)
                all_tar_ids.append(cur_tar_ids)

            evidence = F.softplus(logits)
            alpha = evidence + 1
            S = torch.sum(alpha, dim=1, keepdim=True)

            probs_distribution = alpha / S
            prob_positive = probs_distribution[:, 1]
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
            all_probs.append(prob_positive.detach().cpu())
            all_preds.append(preds.detach().cpu())
            all_labels.append(batch.y.detach().cpu())
            all_uncertainties.append(uncertainty.detach().cpu().view(-1))

            if return_embed and current_embed is not None:
                all_embeddings.append(current_embed.detach().cpu())

    all_indices = np.concatenate(all_indices)
    all_probs = torch.cat(all_probs)
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_uncertainties = torch.cat(all_uncertainties)

    if return_embed:
        total_src_ids = np.concatenate(all_src_ids)
        total_tar_ids = np.concatenate(all_tar_ids)
        all_embeddings = torch.cat(all_embeddings).numpy()
    else:
        total_src_ids, total_tar_ids, all_embeddings = None, None, None

    avg_loss = torch.stack(losses).mean().item()
    acc = binary_accuracy(all_preds, all_labels)
    f1 = binary_f1_score(all_preds, all_labels)
    auroc = binary_auroc(all_probs, all_labels)
    auprc = binary_average_precision(all_probs, all_labels)

    base_results = (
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

    if return_embed:
        return base_results + (total_src_ids, total_tar_ids, all_embeddings)
    else:
        return base_results

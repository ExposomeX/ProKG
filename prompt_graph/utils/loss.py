import torch
import torch.nn.functional as F


def Gprompt_link_loss(node_emb, pos_emb, neg_embs, temperature=0.2):
    r"""
    node_emb: [Batch, Dim]
    pos_emb:  [Batch, Dim]
        neg_embs: [batch, K, dim], including the additional negative-sample dimension K.
    """

    pos_score = torch.exp(F.cosine_similarity(node_emb, pos_emb, dim=-1) / temperature)

    node_emb_expanded = node_emb.unsqueeze(1)

    neg_sim = F.cosine_similarity(node_emb_expanded, neg_embs, dim=-1)

    neg_score = torch.exp(neg_sim / temperature)
    neg_score_sum = neg_score.sum(dim=-1)

    loss = -1 * torch.log(pos_score / (pos_score + neg_score_sum + 1e-8))

    return loss.mean()


def relu_evidence(y):
    return F.relu(y)


def softplus_evidence(y):
    return F.softplus(y)


def kl_divergence(alpha, num_classes, device=None):
    ones = torch.ones([1, num_classes], dtype=torch.float32, device=device)
    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    first_term = (
        torch.lgamma(sum_alpha)
        - torch.lgamma(alpha).sum(dim=1, keepdim=True)
        + torch.lgamma(ones).sum(dim=1, keepdim=True)
        - torch.lgamma(ones.sum(dim=1, keepdim=True))
    )
    second_term = (
        (alpha - ones)
        .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
        .sum(dim=1, keepdim=True)
    )
    return first_term + second_term


def edl_mse_loss(func, y, alpha, epoch, total_epochs, num_classes, device):
    """
    Args:
        y: One-hot ground-truth labels with shape [batch, num_classes].
        alpha: Dirichlet parameters with shape [batch, num_classes].
    """
    S = torch.sum(alpha, dim=1, keepdim=True)

    p_hat = alpha / S

    mse_loss = torch.sum((y - p_hat) ** 2, dim=1, keepdim=True)

    var_loss = torch.sum((p_hat * (1 - p_hat)) / (S + 1), dim=1, keepdim=True)

    annealing_coef = min(1, epoch / 10)

    kl_alpha = (alpha - 1) * (1 - y) + 1

    kl_div = annealing_coef * kl_divergence(kl_alpha, num_classes, device=device)

    return torch.mean(mse_loss + var_loss + kl_div)


def calculate_dice_loss(logits, target, smooth=1e-5):
    """
    logits: Raw model outputs with shape [N, 2].
    target: One-hot encoded labels with shape [N, 2].
    """

    probs = F.softmax(logits, dim=1)[:, 1]
    target_pos = target[:, 1]

    intersection = (probs * target_pos).sum()
    dice_coeff = (2.0 * intersection + smooth) / (
        probs.sum() + target_pos.sum() + smooth
    )
    return 1.0 - dice_coeff

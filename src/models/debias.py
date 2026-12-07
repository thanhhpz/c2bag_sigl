"""
debias.py - Khu thien lech do pho bien (Muc 3.7.3, CT 41-42) + sparse loss (CT 27-28).

Logit Adjustment (Menon et al., 2021):
    - Train : scores = raw + train_gamma * log(freq + eps)
    - Eval  : scores = raw - test_gamma  * log(freq + eps)
"""
import torch
import torch.nn as nn


class PopularityDebiasScorer(nn.Module):
    def __init__(self, num_items, train_gamma=1.0, test_gamma=0.0, eps=1.0):
        super().__init__()
        self.num_items = int(num_items)
        self.eps = float(eps)
        # luu gamma trong buffer de di cung checkpoint
        self.register_buffer('train_gamma', torch.tensor(float(train_gamma)))
        self.register_buffer('test_gamma', torch.tensor(float(test_gamma)))

    def log_popularity(self, item_freq, device):
        if item_freq is None:
            return torch.zeros(self.num_items, device=device)
        freq = item_freq.to(device=device, dtype=torch.float32).clamp(min=0.0)
        return torch.log(freq + self.eps)

    def forward(self, session_repr, all_item_embeddings, item_freq=None):
        # CT (41): diem tho = tich vo huong giua vector phien va embedding item
        raw_scores = session_repr @ all_item_embeddings.t()
        log_pop = self.log_popularity(item_freq, raw_scores.device).unsqueeze(0)
        # CT (42): Logit Adjustment
        if self.training:
            debias_scores = raw_scores + self.train_gamma * log_pop
        else:
            debias_scores = raw_scores - self.test_gamma * log_pop
        return debias_scores, raw_scores


def per_session_keep_ratio(probs, skeleton_mask, edge_batch, num_sessions):
    """Ti le giu canh trung binh tren cac canh KHONG phai skeleton, cho tung phien."""
    cuttable = (~skeleton_mask.bool()).to(probs.dtype)
    sum_probs = torch.zeros(num_sessions, device=probs.device, dtype=probs.dtype)
    sum_probs.index_add_(0, edge_batch, probs * cuttable)
    count_cuttable = torch.zeros(num_sessions, device=probs.device, dtype=probs.dtype)
    count_cuttable.index_add_(0, edge_batch, cuttable)
    ratio = sum_probs / count_cuttable.clamp(min=1.0)
    valid = count_cuttable > 0
    return ratio, valid


def sparse_l2_loss(soft_probs, skeleton_mask, edge_batch, num_sessions,
                   rho_target, lambda_sparse):
    """
    CT (27), (28): phat do lech binh phuong so voi rho_target.
    Tra ve (loss, keep_ratio_trung_binh, penalty).
    """
    ratio, valid = per_session_keep_ratio(soft_probs, skeleton_mask, edge_batch, num_sessions)
    if not valid.any():
        zero = soft_probs.new_tensor(0.0)
        return soft_probs.sum() * 0.0, zero, zero
    penalty = ((ratio[valid] - float(rho_target)) ** 2).mean()
    loss = float(lambda_sparse) * penalty
    return loss, ratio[valid].mean().detach(), penalty.detach()
"""
attention.py - Tong hop cac nut thanh vector dai dien cho ca phien (Muc 3.7.1-3.7.2, CT 37-40).
Dung Segment-Softmax de chuan hoa attention doc lap ben trong tung phien.
"""
import torch
import torch.nn as nn


class SessionAttentionReadout(nn.Module):
    def __init__(self, d_model, d_behavior, last_node_weight=0.5, dropout=0.2):
        super().__init__()
        self.last_node_weight = float(last_node_weight)
        # W_attn, b_attn, w_attn
        self.attn_proj = nn.Linear(2 * d_model + d_behavior, d_model)
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        # W_out, b_out
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h_nodes, behavior_ids, batch_vector, session_last_node_idx, beh_embed_fn):
        num_sessions = session_last_node_idx.shape[0]

        # bieu dien nut cuoi cua tung phien
        h_last_per_session = h_nodes[session_last_node_idx]
        h_last_expanded = h_last_per_session[batch_vector]
        e_beh = beh_embed_fn(behavior_ids)

        # CT (37): diem attention cua tung nut
        concat_feat = torch.cat([h_nodes, e_beh, h_last_expanded], dim=-1)
        hidden = torch.tanh(self.attn_proj(concat_feat))
        scores = self.attn_score(hidden).squeeze(-1)

        # CT (38): segment softmax - chuan hoa RIENG trong tung phien
        # tru gia tri lon nhat cua phien de khong bi tran so khi tinh exp
        seg_max = torch.full((num_sessions,), -1e4, device=scores.device, dtype=scores.dtype)
        seg_max.scatter_reduce_(0, batch_vector, scores, reduce='amax', include_self=True)
        exp_scores = torch.exp(scores - seg_max[batch_vector].detach())
        seg_sum = torch.zeros(num_sessions, device=scores.device, dtype=scores.dtype)
        seg_sum.index_add_(0, batch_vector, exp_scores)
        attn_weights = exp_scores / (seg_sum[batch_vector] + 1e-12)

        # CT (39): vector ngu canh phien = tong co trong so cac nut
        context_repr = torch.zeros(num_sessions, h_nodes.shape[1],
                                   device=h_nodes.device, dtype=h_nodes.dtype)
        context_repr.index_add_(0, batch_vector, attn_weights.unsqueeze(-1) * h_nodes)

        # CT (40): them nut cuoi, Dropout, chieu tuyen tinh, LayerNorm
        fused = self.dropout(context_repr + self.last_node_weight * h_last_per_session)
        session_repr = self.norm(self.out_proj(fused))
        return session_repr, attn_weights
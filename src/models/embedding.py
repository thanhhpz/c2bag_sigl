"""
embedding.py - Khoi tao vector bieu dien ban dau h0 cho tung nut (Muc 3.4.2, CT 11).
    h_k^(0) = Dropout(ReLU(W_0 * [e_item || e_beh || e_pos] + b_0))
"""
import torch
import torch.nn as nn

from src.config import NUM_BEHAVIORS_WITH_SELF


class EventNodeInitializer(nn.Module):
    def __init__(self, num_items, max_pos_len, d_model=128,
                 d_behavior=64, d_pos=32, dropout=0.2):
        super().__init__()
        # CT (8), (9), (10): ba bang embedding
        self.item_embedding = nn.Embedding(num_items, d_model, padding_idx=0)
        self.behavior_embedding = nn.Embedding(NUM_BEHAVIORS_WITH_SELF, d_behavior)
        self.position_embedding = nn.Embedding(max_pos_len, d_pos)
        # W_0 va b_0 cua CT (11)
        self.W_0 = nn.Linear(d_model + d_behavior + d_pos, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def get_item_embeddings(self, item_ids):
        return self.item_embedding(item_ids)

    def get_behavior_embeddings(self, behavior_ids):
        return self.behavior_embedding(behavior_ids)

    def forward(self, node_ids, behavior_ids, pos_ids):
        e_item = self.item_embedding(node_ids)
        e_beh = self.behavior_embedding(behavior_ids)
        # cat pos_ids cho an toan neu vuot max_pos_len
        pos_ids = pos_ids.clamp(max=self.position_embedding.num_embeddings - 1)
        e_pos = self.position_embedding(pos_ids)
        # CT (11): ghep noi + ReLU + Dropout
        concat = torch.cat([e_item, e_beh, e_pos], dim=-1)
        h = torch.relu(self.W_0(concat))
        return self.dropout(h)
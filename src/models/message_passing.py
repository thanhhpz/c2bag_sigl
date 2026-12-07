"""
message_passing.py - Lan truyen thong diep K tang (Muc 3.6, CT 29-35).
    1. msg = exp(-beta * delta_t) * Linear([h_src || e_beh_src || e_beh_dst])
    2. chuan hoa trong so theo in-degree cua nut dich
    3. cap nhat bang gated residual + LayerNorm
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EventMessagePassing(nn.Module):
    def __init__(self, d_model, d_behavior, num_layers=1, init_beta=0.1,
                 dropout=0.2, eps=1e-8, use_decay=True):
        super().__init__()
        self.num_layers = int(num_layers)
        self.eps = float(eps)
        self.use_decay = bool(use_decay)
        self.dropout = nn.Dropout(dropout)

        # CT (35): beta = softplus(raw_beta) > 0. Chon raw_beta de luc dau beta = init_beta
        init_raw_beta = math.log(math.expm1(float(init_beta)))
        self.raw_beta = nn.Parameter(torch.tensor(init_raw_beta, dtype=torch.float32))

        self.msg_linears = nn.ModuleList()
        self.gate_linears = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for _ in range(self.num_layers):
            # CT (29): thong diep = Linear([h_src || e_beh_src || e_beh_dst])
            self.msg_linears.append(nn.Linear(d_model + 2 * d_behavior, d_model))
            # CT (33): cong gate = Linear([h_cu || agg_moi])
            self.gate_linears.append(nn.Linear(2 * d_model, d_model))
            self.layer_norms.append(nn.LayerNorm(d_model))

    def get_beta(self):
        return F.softplus(self.raw_beta)

    def forward(self, h0, graph, edge_weights, beh_embed_fn):
        # ablation: bo han GNN
        if self.num_layers == 0:
            return h0

        num_nodes = h0.shape[0]
        src = graph['edge_index'][0]
        dst = graph['edge_index'][1]
        e_beh_src = beh_embed_fn(graph['edge_beh_src'])
        e_beh_dst = beh_embed_fn(graph['edge_beh_dst'])

        # CT (30): he so suy giam theo thoi gian
        if self.use_decay:
            beta = self.get_beta()
            delta_t = graph['edge_dt'].float()
            decay = torch.exp(-beta * delta_t).unsqueeze(-1)
        else:
            decay = h0.new_ones((edge_weights.shape[0], 1))

        # CT (31): chuan hoa trong so canh theo tong trong so cac canh di vao nut dich
        # (moi nut co self-loop nen tong >= 1, khong chia cho 0)
        in_degree_weight = torch.zeros(num_nodes, device=h0.device, dtype=edge_weights.dtype)
        in_degree_weight.index_add_(0, dst, edge_weights)
        normalized_edge_weight = (edge_weights / (in_degree_weight[dst] + self.eps)).unsqueeze(-1)

        h_nodes = h0
        for layer_idx in range(self.num_layers):
            msg_input = torch.cat([h_nodes[src], e_beh_src, e_beh_dst], dim=-1)
            message = self.dropout(self.msg_linears[layer_idx](msg_input))
            # CT (32): cong don co trong so vao nut dich
            weighted_message = message * decay * normalized_edge_weight
            aggregated_message = torch.zeros_like(h_nodes)
            aggregated_message.index_add_(0, dst, weighted_message)
            # CT (33): cong gate quyet dinh nhan bao nhieu thong tin moi
            update_gate = torch.sigmoid(
                self.gate_linears[layer_idx](torch.cat([h_nodes, aggregated_message], dim=-1)))
            # CT (34): phan du co gate + LayerNorm
            h_nodes = self.layer_norms[layer_idx](h_nodes + update_gate * aggregated_message)
        return h_nodes
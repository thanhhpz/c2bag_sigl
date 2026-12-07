"""
edge_sampler.py - Hoc mat na cat tia canh nhieu bang Gumbel-Sigmoid + STE (Muc 3.5, CT 12-26).

Che do:
    learned : hoc mat na dua tren ngu canh (mac dinh)
    none    : giu tat ca canh
    random  : cat ngau nhien voi xac suat giu = rho_target
Canh skeleton (self-loop, canh dinh toi purchase/cart) LUON duoc giu.
"""
import math
import torch
import torch.nn as nn

from src.config import NUM_BEHAVIORS_WITH_SELF


class ContextEdgeSampler(nn.Module):
    def __init__(self, d_model, d_behavior, d_pos, num_buckets=16,
                 d_transition=16, sampler_rank=16, init_tau=1.0,
                 min_tau=0.2, threshold=0.5, dropout=0.2,
                 edge_mode='learned', rho_target=0.4,
                 use_transition=True, max_delta_t=30.0, init_keep_bias=2.0):
        super().__init__()
        self.edge_mode = edge_mode
        self.rho_target = rho_target
        self.use_transition = use_transition
        self.num_buckets = num_buckets
        self.min_tau = min_tau
        self.threshold = threshold
        self.max_delta_t = max_delta_t

        # tau la buffer de duoc luu cung state_dict khi checkpoint
        self.register_buffer('tau', torch.tensor(float(init_tau)))

        # CT (12)-(14): embedding roi rac hoa cho dac trung canh
        self.dist_embedding = nn.Embedding(num_buckets, d_pos)
        self.rel_embedding = nn.Embedding(num_buckets, d_pos)
        self.dt_embedding = nn.Embedding(num_buckets, d_pos)
        # embedding cap chuyen tiep hanh vi (nguon, dich)
        self.transition_embedding = nn.Embedding(
            NUM_BEHAVIORS_WITH_SELF * NUM_BEHAVIORS_WITH_SELF, d_transition)

        context_dim = 3 * d_pos + 2 * d_behavior + d_transition + 2 * d_model
        self.context_norm = nn.LayerNorm(context_dim)
        self.dropout = nn.Dropout(dropout)
        # CT (16): U, V la 2 phep chieu hang thap; linear la thanh phan tuyen tinh
        self.U = nn.Linear(context_dim, sampler_rank, bias=False)
        self.V = nn.Linear(context_dim, sampler_rank, bias=False)
        self.linear_w = nn.Linear(context_dim, 1, bias=True)
        # bias duong -> luc dau xac suat giu canh cao, tranh cat nham som
        nn.init.constant_(self.linear_w.bias, float(init_keep_bias))

    def set_temperature(self, tau):
        # CT (24): chan duoi tau_min
        with torch.no_grad():
            self.tau.fill_(max(self.min_tau, float(tau)))

    def _bucket_int(self, values):
        return values.long().clamp(0, self.num_buckets - 1)

    def _bucket_dt(self, delta_t):
        # chia bucket theo thang log de phan giai tot khoang thoi gian ngan
        normalized_log = torch.log1p(delta_t.clamp(min=0.0)) / math.log1p(self.max_delta_t)
        bucket_ids = (normalized_log * (self.num_buckets - 1)).long()
        return bucket_ids.clamp(0, self.num_buckets - 1)

    def _build_context(self, h_initial, graph, behavior_embed_fn):
        """CT (15): ghep cac tin hieu cua canh thanh 1 vector ngu canh c_e."""
        src = graph['edge_index'][0]
        dst = graph['edge_index'][1]
        behavior_src = graph['edge_beh_src']
        behavior_dst = graph['edge_beh_dst']

        emb_dist = self.dist_embedding(self._bucket_int(graph['edge_dist_end']))   # CT (12)
        emb_rel = self.rel_embedding(self._bucket_int(graph['edge_rel']))          # CT (13)
        emb_dt = self.dt_embedding(self._bucket_dt(graph['edge_dt']))              # CT (14)
        emb_beh_src = behavior_embed_fn(behavior_src)
        emb_beh_dst = behavior_embed_fn(behavior_dst)

        if self.use_transition:
            transition_ids = behavior_src * NUM_BEHAVIORS_WITH_SELF + behavior_dst
            emb_transition = self.transition_embedding(transition_ids)
        else:
            emb_transition = torch.zeros(
                behavior_src.shape[0], self.transition_embedding.embedding_dim,
                device=h_initial.device, dtype=h_initial.dtype)

        context = torch.cat([
            emb_dist, emb_rel, emb_dt, emb_beh_src, emb_beh_dst,
            emb_transition, h_initial[src], h_initial[dst],
        ], dim=-1)
        return self.context_norm(context)

    def _compute_logits(self, context):
        context = self.dropout(context)
        bilinear_term = (self.U(context) * self.V(context)).sum(dim=-1)
        linear_term = self.linear_w(context).squeeze(-1)
        return bilinear_term + linear_term

    def forward(self, h_initial, graph, behavior_embed_fn):
        """
        Tra ve:
            edge_weights    : [E] trong so dua vao MessagePassing
            keep_prob_soft  : [E] xac suat mem (de tinh sparse loss)
            keep_mask_hard  : [E] mat na nhi phan {0,1}
        """
        skeleton_mask = graph['edge_skeleton'].bool()
        num_edges = skeleton_mask.shape[0]
        ones = torch.ones(num_edges, device=h_initial.device, dtype=h_initial.dtype)

        # che do 1: giu tat ca
        if self.edge_mode == 'none':
            return ones, ones, ones

        # che do 2: cat ngau nhien
        if self.edge_mode == 'random':
            keep_probs_const = torch.full(
                (num_edges,), self.rho_target, device=h_initial.device, dtype=h_initial.dtype)
            keep_mask_hard = torch.where(
                skeleton_mask, ones, torch.bernoulli(keep_probs_const))
            keep_prob_soft = torch.where(skeleton_mask, ones, keep_probs_const)
            return keep_mask_hard, keep_prob_soft, keep_mask_hard

        # che do 3: hoc mat na (learned)
        context = self._build_context(h_initial, graph, behavior_embed_fn)
        logits = self._compute_logits(context)

        if self.training:
            # CT (17): nhieu Logistic; CT (18): xac suat giu mem
            uniform_noise = torch.rand_like(logits).clamp(1e-6, 1.0 - 1e-6)
            logistic_noise = torch.log(uniform_noise) - torch.log1p(-uniform_noise)
            keep_prob_soft = torch.sigmoid((logits + logistic_noise) / self.tau)
            keep_mask_hard = (keep_prob_soft > self.threshold).to(keep_prob_soft.dtype)
            # CT (20) - Straight-Through: forward dung hard, backward qua soft
            edge_weights = (keep_mask_hard.detach()
                            - keep_prob_soft.detach()
                            + keep_prob_soft)
        else:
            # CT (21)-(23): luc danh gia khong them nhieu
            keep_prob_soft = torch.sigmoid(logits / self.tau)
            keep_mask_hard = (keep_prob_soft > self.threshold).to(keep_prob_soft.dtype)
            edge_weights = keep_mask_hard

        # CT (25), (26): canh skeleton luon duoc giu voi trong so 1
        edge_weights = torch.where(skeleton_mask, ones, edge_weights)
        keep_prob_soft = torch.where(skeleton_mask, ones, keep_prob_soft)
        keep_mask_hard = torch.where(skeleton_mask, ones, keep_mask_hard)
        return edge_weights, keep_prob_soft, keep_mask_hard
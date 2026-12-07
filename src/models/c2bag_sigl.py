"""
c2bag_sigl.py - Mo hinh C2BAG-SIGL tong (Muc 3.4-3.8).
Luong chay 1 batch:
    do thi batch
      -> EventNodeInitializer (CT 11)
      -> ContextEdgeSampler   (CT 12-26)
      -> EventMessagePassing  (CT 29-35)
      -> SessionAttentionReadout (CT 37-40)
      -> PopularityDebiasScorer  (CT 41-42)
      -> compute_loss         (CT 43-50)

Primal-Dual (Muc 3.5.3):
    lambda <- clip(lambda + eta * (G - tol), 0, lambda_max)
    G = sparse_penalty cua batch hien tai (khong co gradient).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import NUM_BEHAVIORS
from src.models.embedding import EventNodeInitializer
from src.models.edge_sampler import ContextEdgeSampler
from src.models.message_passing import EventMessagePassing
from src.models.attention import SessionAttentionReadout
from src.models.debias import PopularityDebiasScorer, sparse_l2_loss


def sampled_softmax_loss(scores, target, num_neg=1000, temperature=1.0,
                         min_negative_id=2):
    """
    CT (43)-(45): sampled softmax voi logQ correction.
    Thay vi softmax tren toan bo V item, chi so sanh nhan dung voi num_neg item am.
    """
    batch_size, vocab_size = scores.shape
    device = scores.device
    target = target.long().view(-1, 1)

    positive_logits = scores.gather(1, target)
    negative_indices = torch.randint(
        min_negative_id, vocab_size, (batch_size, num_neg), device=device)
    negative_logits = scores.gather(1, negative_indices)
    # cong ln(V - 2) de xap xi full softmax
    correction = torch.log(torch.tensor(float(vocab_size - min_negative_id),
                                        device=device))
    negative_logits = negative_logits + correction
    # am trung nhan -> bo
    hit_mask = (negative_indices == target)
    negative_logits = negative_logits.masked_fill(hit_mask, float('-inf'))

    logits = torch.cat([positive_logits, negative_logits], dim=1) / float(temperature)
    labels = torch.zeros(batch_size, dtype=torch.long, device=device)
    return F.cross_entropy(logits, labels)


class C2BAG_SIGL(nn.Module):
    def __init__(self, num_items, item_freq, args):
        super().__init__()
        self.num_items = int(num_items)
        self.rho_target = float(args.rho_target)
        self.use_sparse = (args.edge_mode == 'learned' and args.lambda_sparse > 0)
        self.lambda_sparse = float(args.lambda_sparse)
        self.behavior_loss_weight = float(args.behavior_loss_weight)
        self.num_neg = int(args.num_neg)
        self.temperature = float(getattr(args, 'temperature', 1.0))
        self.num_special_ids = 2

        # ---- Primal-Dual: lambda la he so nhan Lagrange, cap nhat sau moi buoc ----
        self.primal_dual = bool(getattr(args, 'primal_dual', False))
        self.eta_lambda = float(getattr(args, 'eta_lambda', 0.01))
        self.sparse_tol = float(getattr(args, 'sparse_tol', 1e-3))
        self.lambda_max = float(getattr(args, 'lambda_max', 1.0))
        # luu lambda trong buffer de di cung checkpoint
        self.register_buffer('lambda_sparse_t',
                             torch.tensor(float(args.lambda_sparse)))

        self.node_initializer = EventNodeInitializer(
            num_items=num_items, max_pos_len=args.max_len,
            d_model=args.d_model, d_behavior=args.d_behavior,
            d_pos=args.d_pos, dropout=args.dropout)
        self.edge_sampler = ContextEdgeSampler(
            d_model=args.d_model, d_behavior=args.d_behavior, d_pos=args.d_pos,
            num_buckets=args.num_buckets, d_transition=args.d_transition,
            sampler_rank=args.sampler_rank, init_tau=args.init_tau,
            min_tau=args.min_tau, threshold=args.threshold, dropout=args.dropout,
            edge_mode=args.edge_mode, rho_target=args.rho_target,
            use_transition=not args.no_transition,
            max_delta_t=getattr(args, 'max_delta_t', 30.0),
            init_keep_bias=getattr(args, 'init_keep_bias', 2.0))
        self.message_passing = EventMessagePassing(
            d_model=args.d_model, d_behavior=args.d_behavior,
            num_layers=args.mp_layers, init_beta=args.init_beta,
            dropout=args.dropout, use_decay=not args.no_decay)
        self.readout = SessionAttentionReadout(
            d_model=args.d_model, d_behavior=args.d_behavior,
            last_node_weight=args.last_node_weight, dropout=args.dropout)
        self.debias_scorer = PopularityDebiasScorer(
            num_items=num_items, train_gamma=args.train_gamma,
            test_gamma=args.test_gamma, eps=args.freq_eps)
        # CT (46): du doan hanh vi tiep theo (nhiem vu phu)
        self.behavior_predictor = nn.Linear(args.d_model, NUM_BEHAVIORS)

    def update_lambda(self, penalty):
        """
        Dual ascent (Muc 3.5.3): lambda <- clip(lambda + eta * (G - tol), 0, lambda_max).
        G = penalty cua batch hien tai (khong co gradient).
        """
        if not (self.use_sparse and self.primal_dual):
            return
        with torch.no_grad():
            new_value = (self.lambda_sparse_t
                         + self.eta_lambda * (float(penalty) - self.sparse_tol))
            self.lambda_sparse_t.copy_(new_value.clamp(0.0, self.lambda_max))

    def encode(self, graph):
        """Tu do thi batch ra vector phien [B, d_model]."""
        behavior_embed_fn = self.node_initializer.get_behavior_embeddings

        h_initial = self.node_initializer(
            node_ids=graph['node_items'],
            behavior_ids=graph['node_behs'],
            pos_ids=graph['node_pos'])
        edge_weights, keep_prob_soft, keep_mask_hard = self.edge_sampler(
            h_initial, graph, behavior_embed_fn)
        h_nodes = self.message_passing(
            h_initial, graph, edge_weights, behavior_embed_fn)
        session_vector, attn_weights = self.readout(
            h_nodes=h_nodes, behavior_ids=graph['node_behs'],
            batch_vector=graph['batch_vector'],
            session_last_node_idx=graph['last_node_idx'],
            beh_embed_fn=behavior_embed_fn)

        edge_batch = graph['batch_vector'][graph['edge_index'][1]]
        auxiliary = {
            'soft_probs': keep_prob_soft,
            'hard_mask': keep_mask_hard,
            'skeleton_mask': graph['edge_skeleton'],
            'edge_batch': edge_batch,
            'num_sessions': int(graph['num_sessions']),
            'attn_weights': attn_weights,
        }
        return session_vector, auxiliary

    def forward(self, graph, item_freq=None):
        session_vector, auxiliary = self.encode(graph)
        all_embeddings = self.node_initializer.get_item_embeddings(
            torch.arange(self.num_items, device=session_vector.device))
        scores, raw_scores = self.debias_scorer(
            session_vector, all_embeddings, item_freq)
        auxiliary['raw_scores'] = raw_scores
        auxiliary['behavior_logits'] = self.behavior_predictor(session_vector)
        return scores, auxiliary

    def compute_loss(self, scores, target_items, auxiliary, target_behaviors=None):
        device = scores.device

        # CT (43)-(45): loss chinh
        item_loss = sampled_softmax_loss(
            scores=scores, target=target_items.to(device),
            num_neg=self.num_neg, temperature=self.temperature,
            min_negative_id=self.num_special_ids)

        # CT (27), (28): sparse loss + Primal-Dual
        sparse_loss = torch.zeros((), device=device)
        sparse_penalty = torch.zeros((), device=device)
        keep_soft = torch.zeros((), device=device)
        if self.use_sparse:
            sparse_loss, keep_soft, sparse_penalty = sparse_l2_loss(
                soft_probs=auxiliary['soft_probs'],
                skeleton_mask=auxiliary['skeleton_mask'],
                edge_batch=auxiliary['edge_batch'],
                num_sessions=auxiliary['num_sessions'],
                rho_target=self.rho_target,
                lambda_sparse=float(self.lambda_sparse_t))

        # CT (46), (47): behavior loss (nhiem vu phu)
        behavior_loss = torch.zeros((), device=device)
        if target_behaviors is not None:
            target_behaviors = target_behaviors.to(device).long()
            valid_mask = (target_behaviors >= 0) & (target_behaviors < NUM_BEHAVIORS)
            if valid_mask.any():
                behavior_loss = F.cross_entropy(
                    auxiliary['behavior_logits'][valid_mask],
                    target_behaviors[valid_mask])

        # CT (50): tong loss
        total_loss = (item_loss
                      + sparse_loss
                      + self.behavior_loss_weight * behavior_loss)

        # ti le canh duoc giu (chi de theo doi)
        with torch.no_grad():
            cuttable_mask = ~auxiliary['skeleton_mask']
            if cuttable_mask.any():
                keep_hard = auxiliary['hard_mask'][cuttable_mask].mean()
            else:
                keep_hard = torch.zeros(())

        info = {
            'item_loss': item_loss.detach(),
            'behavior_loss': behavior_loss.detach(),
            'sparse_loss': sparse_loss.detach(),
            'sparse_penalty': sparse_penalty.detach(),
            'lambda_sparse': self.lambda_sparse_t.detach(),
            'keep_soft': keep_soft.detach(),
            'keep_hard': keep_hard.detach(),
            'beta': self.message_passing.get_beta().detach(),
        }
        return total_loss, info
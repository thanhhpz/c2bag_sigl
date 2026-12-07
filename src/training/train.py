"""
train.py - Gop entry point + class Trainer.

Chay thu nhanh:
    python -m src.training.train --epochs 2 --max_train_batches 20 --max_eval_batches 10 --tag thu
Chay that:
    python -m src.training.train --seed 42

Ket qua nam trong results/retailrocket_<tag>_seed<seed>/ gom:
    best_model.pth, last_checkpoint.pth, test_eval.npz, result.json

    Cac buoc chinh:
    - Train tung epoch, cap nhat lambda theo Primal-Dual sau moi optimizer.step()
    - Danh gia Val moi epoch, luu model tot nhat theo Recall@20
    - Danh gia Test 1 lan voi model tot nhat
    - In canh bao neu mo hinh chua hoi tu hoac gamma_test lam mat tac dung debias

    Tinh nang Checkpoint:
    - Tu dong luu last_checkpoint.pth sau moi epoch.
    - Neu bi ngat va chay lai CUNG LENH, se tu dong resume tu epoch tiep theo.
    - Muon train lai tu dau, hay xoa file last_checkpoint.pth trong thu muc ket qua.
"""
import json
import os
import pickle
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (get_args, PROTECTED_BEHAVIORS, TIME_SCALE,
                        BEHAVIOR_NAMES)
from src.datasets.dataset import SessionDataset, GraphCollate
from src.graph.graph_builder import make_protected_lookup
from src.training.metrics import (K_VALUES, metrics_from_ranks, head_tail_masks,
                                   ips_recall)
from src.models.c2bag_sigl import C2BAG_SIGL

CKPT_NAME = 'last_checkpoint.pth'

# 1. Tien ich
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pickle(path):
    with open(path, 'rb') as file_handle:
        return pickle.load(file_handle)


def graph_to_device(graph, device):
    return {
        key: (value.to(device) if torch.is_tensor(value) else value)
        for key, value in graph.items()
    }


# 2. Danh gia - tra ve thu hang cua item dung
@torch.no_grad()
def evaluate(model, data_loader, device, item_freq=None,
             max_batches=0, keep_unk=False):
    """
    Tra ve thu hang cua item dung cho tung mau (xep hang tren TOAN BO item).
    PAD luon bi loai. UNK bi loai neu keep_unk=False.
    """
    model.eval()
    all_ranks = []
    # num_special_ids = 1 if keep_unk else 2
    # Luon loai bo PAD (0) va UNK (1) khoi danh sach xep hang
    # Neu nhan that la UNK, diem se la -1e9 -> Tu dong tinh la TRUOT
    num_special_ids = 2

    for batch_index, batch in enumerate(data_loader):
        if max_batches and batch_index >= max_batches:
            break
        graph = graph_to_device(batch['graph'], device)
        target_items = batch['target_item'].to(device)

        scores, _ = model(graph, item_freq=item_freq)
        scores[:, :num_special_ids] = -1e9

        target_scores = scores.gather(1, target_items.view(-1, 1))
        ranks = (scores > target_scores).sum(dim=1) + 1
        all_ranks.append(ranks.cpu())

    return torch.cat(all_ranks).numpy().astype(np.int64)


def format_metrics(metrics):
    return 'Recall@20=%.4f  MRR@20=%.4f  NDCG@20=%.4f' % (
        metrics['Recall@20'], metrics['MRR@20'], metrics['NDCG@20'])


# 3. Class Trainer
class Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 optimizer, args, device, save_dir, item_freq=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.args = args
        self.device = device
        self.save_dir = save_dir
        self.item_freq = item_freq
        self.keep_unk = bool(args.__dict__.get('keep_unk', False))
        os.makedirs(save_dir, exist_ok=True)

        self.best_val_recall = -1.0
        self.best_epoch = -1
        self.patience_counter = 0
        self.history = []
        self.start_epoch = 1
        self.ckpt_path = os.path.join(self.save_dir, CKPT_NAME)

    def _save_checkpoint(self, epoch):
        """Luu toan bo trang thai de co the resume"""
        state = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_recall': self.best_val_recall,
            'best_epoch': self.best_epoch,
            'patience_counter': self.patience_counter,
            'history': self.history,
            'torch_rng_state': torch.get_rng_state(),
            'numpy_rng_state': np.random.get_state(),
            'python_rng_state': random.getstate(),
        }
        tmp_path = self.ckpt_path + '.tmp'
        torch.save(state, tmp_path)
        os.replace(tmp_path, self.ckpt_path) # Ghi nguyen tu

    def _load_checkpoint(self):
        """Kiem tra va load checkpoint neu co"""
        if not os.path.exists(self.ckpt_path):
            return False
        
        print(f"\n>>> Tim thay checkpoint tai: {self.ckpt_path}")
        checkpoint = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_recall = checkpoint['best_val_recall']
        self.best_epoch = checkpoint['best_epoch']
        self.patience_counter = checkpoint['patience_counter']
        self.history = checkpoint['history']
        self.start_epoch = checkpoint['epoch'] + 1
        
        # Khoi phuc Random State
        torch.set_rng_state(checkpoint['torch_rng_state'])
        np.random.set_state(checkpoint['numpy_rng_state'])
        random.setstate(checkpoint['python_rng_state'])
        
        print(f">>> DA RESUME: Da hoan thanh {checkpoint['epoch']} epoch. Tiep tuc tu epoch {self.start_epoch}...")
        return True

    def train_epoch(self, epoch):
        self.model.train()
        running_sums = {
            'loss': 0.0,
            'item_loss': 0.0,
            'keep_hard': 0.0,
            'beta': 0.0,
            'lambda': 0.0,
        }
        num_batches = 0

        progress_bar = tqdm(self.train_loader,
                            desc="Epoch %d [Train]" % epoch, leave=False)
        for batch_index, batch in enumerate(progress_bar):
            if self.args.max_train_batches and batch_index >= self.args.max_train_batches:
                break

            graph = graph_to_device(batch['graph'], self.device)
            target_items = batch['target_item'].to(self.device)
            target_behaviors = batch['target_beh'].to(self.device)

            scores, auxiliary = self.model(graph, item_freq=self.item_freq)
            loss, info = self.model.compute_loss(
                scores, target_items, auxiliary, target_behaviors)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # Primal-Dual: cap nhat lambda SAU optimizer.step()
            if hasattr(self.model, 'update_lambda'):
                self.model.update_lambda(info['sparse_penalty'])

            running_sums['loss'] += loss.item()
            running_sums['item_loss'] += float(info['item_loss'])
            running_sums['keep_hard'] += float(info['keep_hard'])
            running_sums['beta'] += float(info['beta'])
            running_sums['lambda'] += float(info.get('lambda_sparse', 0.0))
            num_batches += 1

            progress_bar.set_postfix({'loss': '%.4f' % loss.item()})

        num_batches = max(1, num_batches)
        return {key: value / num_batches for key, value in running_sums.items()}

    def fit(self):
        # Thu load checkpoint xem co chay tiep khong
        self._load_checkpoint()
        
        args = self.args
        for epoch in range(self.start_epoch, args.epochs + 1):
            start_time = time.time()

            # giam dan nhiet do tau tu init_tau xuong min_tau
            progress = (epoch - 1) / max(1, args.epochs - 1)
            tau = args.init_tau - (args.init_tau - args.min_tau) * progress
            self.model.edge_sampler.set_temperature(tau)

            train_stats = self.train_epoch(epoch)

            val_ranks = evaluate(
                self.model, self.val_loader, self.device,
                item_freq=self.item_freq,
                max_batches=args.max_eval_batches,
                keep_unk=self.keep_unk)
            val_metrics = metrics_from_ranks(val_ranks, K_VALUES)

            elapsed = time.time() - start_time
            print('Epoch %d | loss=%.4f | val Recall@20=%.4f | '
                  'giu canh=%.2f | lambda=%.4f | %.0fs'
                  % (epoch, train_stats['loss'], val_metrics['Recall@20'],
                     train_stats['keep_hard'], train_stats['lambda'], elapsed))

            self.history.append({
                'epoch': epoch,
                'train_loss': train_stats['loss'],
                'val_metrics': val_metrics,
                'time': elapsed,
            })

            # chon epoch tot nhat theo Recall@20 tren Val
            recall_at_20 = val_metrics['Recall@20']
            if recall_at_20 > self.best_val_recall:
                self.best_val_recall = recall_at_20
                self.best_epoch = epoch
                self.patience_counter = 0
                torch.save(self.model.state_dict(),
                           os.path.join(self.save_dir, 'best_model.pth'))
                print('  -> Saved best model (Recall@20=%.4f)' % recall_at_20)
            else:
                self.patience_counter += 1
                if self.patience_counter >= args.patience:
                    print('Early stopping at epoch %d' % epoch)
                    self._save_checkpoint(epoch)
                    break
            
            # LUU CHECKPOINT SAU MOI EPOCH
            self._save_checkpoint(epoch)

        # canh bao chua hoi tu
        if self.best_epoch >= args.epochs - 2:
            print('CANH BAO: best_epoch=%d gan epoch cuoi (%d)'
                  % (self.best_epoch, args.epochs))
            print('-> Mo hinh co the CHUA HOI TU. Nen tang --epochs.')

    def test(self):
        """
        Nap model tot nhat, danh gia Test 1 lan, luu test_eval.npz + result.json.
        Neu eval_gamma_extra > 0 va test_gamma = 0, danh gia them 1 lan nua
        voi gamma_test > 0 de so sanh tac dung debias.
        """
        self.model.load_state_dict(
            torch.load(os.path.join(self.save_dir, 'best_model.pth'),
                       map_location=self.device, weights_only=False))

        test_ranks = evaluate(
            self.model, self.test_loader, self.device,
            item_freq=self.item_freq,
            max_batches=self.args.max_eval_batches,
            keep_unk=self.keep_unk)
        num_test_samples = len(test_ranks)

        # lay thong tin nhan tu test.pkl (cung thu tu mau)
        test_data = load_pickle(os.path.join(self.args.data_dir, 'test.pkl'))
        label_positions = (test_data['offsets'][test_data['sample_session']]
                           + test_data['sample_t'])
        target_items = test_data['items'][label_positions][:num_test_samples].astype(np.int64)
        target_behaviors = test_data['behs'][label_positions][:num_test_samples].astype(np.int64)
        repeat_mask = test_data['sample_repeat'][:num_test_samples]
        prefix_lengths = test_data['sample_t'][:num_test_samples]

        report = {
            'overall': metrics_from_ranks(test_ranks, K_VALUES),
            'converged': bool(self.best_epoch < self.args.epochs - 2),
            'best_epoch': self.best_epoch,
        }
        print('\n KET QUA TEST (%d mau, epoch tot nhat = %d) '
              % (num_test_samples, self.best_epoch))
        print('Tong the      :', format_metrics(report['overall']))

        # nhom item moi / lap lai
        for group_name, group_mask in (
            ('item_moi', ~repeat_mask), ('item_lap_lai', repeat_mask)):
            if group_mask.any():
                report[group_name] = dict(
                    metrics_from_ranks(test_ranks[group_mask], (20,)),
                    n=int(group_mask.sum()))
                print('%-14s: %s (n=%d)'
                      % (group_name, format_metrics(report[group_name]),
                         group_mask.sum()))

        # theo hanh vi cua nhan
        for behavior_id, behavior_name in enumerate(BEHAVIOR_NAMES):
            behavior_mask = target_behaviors == behavior_id
            if behavior_mask.any():
                report[behavior_name] = dict(
                    metrics_from_ranks(test_ranks[behavior_mask], (20,)),
                    n=int(behavior_mask.sum()))
                print('%-14s: %s (n=%d)'
                      % (behavior_name, format_metrics(report[behavior_name]),
                         behavior_mask.sum()))

        # Head / Tail va IPS-Recall
        meta = load_pickle(os.path.join(self.args.data_dir, 'meta.pkl'))
        is_head, is_tail = head_tail_masks(meta['item_freq'])
        for group_name, group_mask in (
            ('head', is_head[target_items]), ('tail', is_tail[target_items])):
            if group_mask.any():
                report[group_name] = dict(
                    metrics_from_ranks(test_ranks[group_mask], (20,)),
                    n=int(group_mask.sum()))
                print('%-14s: %s (n=%d)'
                      % (group_name, format_metrics(report[group_name]),
                         group_mask.sum()))
        report['ips_recall@20'] = ips_recall(
            test_ranks, target_items, meta['item_freq'], 20)
        print('IPS-Recall@20 : %.4f' % report['ips_recall@20'])

        # danh gia bo sung voi gamma_test > 0 (neu bat)
        if (self.args.test_gamma == 0.0
                and self.args.eval_gamma_extra > 0
                and hasattr(self.model, 'debias_scorer')):
            print('\n--- Danh gia bo sung voi test_gamma=%.2f ---'
                  % self.args.eval_gamma_extra)
            self.model.debias_scorer.test_gamma.fill_(self.args.eval_gamma_extra)
            extra_ranks = evaluate(
                self.model, self.test_loader, self.device,
                item_freq=self.item_freq,
                max_batches=self.args.max_eval_batches,
                keep_unk=self.keep_unk)
            extra_metrics = metrics_from_ranks(extra_ranks, K_VALUES)
            print('  test_gamma=%.2f: %s'
                  % (self.args.eval_gamma_extra, format_metrics(extra_metrics)))
            report['test_gamma_extra'] = {
                'gamma': self.args.eval_gamma_extra,
                'metrics': extra_metrics,
            }
            self.model.debias_scorer.test_gamma.fill_(0.0)

        # canh bao gamma_test = 0 lam mat tac dung debias
        if self.args.train_gamma > 0 and self.args.test_gamma == 0.0:
            print('CANH BAO: train_gamma=%.2f > 0 nhung test_gamma=0'
                  % self.args.train_gamma)
            print('-> Logit Adjustment o pha suy luan bi VO HIEU HOA.')
            print('-> Mo hinh chi BOOST item pho bien, KHONG debias that su.')
            print('-> Nen chay them voi --test_gamma 0.25 hoac 0.5 de so sanh.')

        # luu ket qua
        np.savez(
            os.path.join(self.save_dir, 'test_eval.npz'),
            ranks=test_ranks,
            targets=target_items,
            target_beh=target_behaviors,
            repeat=repeat_mask,
            prefix_len=prefix_lengths,
            session=test_data['sample_session'][:num_test_samples])
        with open(os.path.join(self.save_dir, 'result.json'), 'w') as file_handle:
            json.dump({
                'args': vars(self.args),
                'num_params': sum(p.numel() for p in self.model.parameters()),
                'best_epoch': self.best_epoch,
                'best_val_recall20': self.best_val_recall,
                'test': report,
                'history': self.history,
            }, file_handle, indent=2)
        print('Da luu vao', self.save_dir)
        return report


# 4. Main - entry point
def main():
    args = get_args()
    set_seed(args.seed)

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print('Thiet bi:', device)

    # du lieu
    meta = load_pickle(os.path.join(args.data_dir, 'meta.pkl'))
    splits = {
        split_name: load_pickle(os.path.join(args.data_dir, split_name + '.pkl'))
        for split_name in ('train', 'val', 'test')
    }
    num_items = meta['num_items']
    item_freq = torch.tensor(meta['item_freq'], dtype=torch.float32)
    keep_unk = bool(meta.get('keep_unk', False))

    # --no_skeleton: khong bao ve hanh vi nao (canh tu noi van luon duoc giu)
    protected_ids = [] if args.no_skeleton else PROTECTED_BEHAVIORS
    protected_lookup = make_protected_lookup(protected_ids)
    graph_collate = GraphCollate(protected_lookup, TIME_SCALE)

    def make_data_loader(split_name, shuffle):
        dataset = SessionDataset(splits[split_name], args.max_len)
        return DataLoader(dataset, batch_size=args.batch_size,
                          shuffle=shuffle, collate_fn=graph_collate)

    train_loader = make_data_loader('train', True)
    val_loader = make_data_loader('val', False)
    test_loader = make_data_loader('test', False)

    # mo hinh
    model = C2BAG_SIGL(num_items, item_freq, args).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print('So tham so: {:,}'.format(num_params))
    print('Primal-Dual:', 'BAT' if model.primal_dual else 'TAT')
    print('keep_unk   :', keep_unk)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    save_dir = os.path.join(
        args.out_dir, 'retailrocket_%s_seed%d' % (args.tag, args.seed))
    os.makedirs(save_dir, exist_ok=True)

    # huan luyen + danh gia
    trainer = Trainer(
        model, train_loader, val_loader, test_loader,
        optimizer, args, device, save_dir, item_freq=item_freq)
    trainer.fit()
    trainer.test()


if __name__ == '__main__':
    main()
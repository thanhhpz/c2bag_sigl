"""
significance.py - Kiem dinh y nghia thong ke o cap do PHIEN (sua loi p ~ 1e-187 o Bang 4-6).

Van de cu: kiem dinh Wilcoxon chay tren ~35.000 tien to, nhung nhieu tien to cat tu cung
1 phien nen KHONG doc lap -> p-value nho phi thuc te.

Cach lam o day:
  1. Voi moi mo hinh, doc ranks cua tung seed tu test_eval.npz, tinh hit@K (0/1) cho tung tien to,
     roi LAY TRUNG BINH QUA CAC SEED (khu nhieu khoi tao).
  2. Gop theo phien (cot 'session'), tinh hieu hit giua 2 mo hinh theo phien.
  3. Cluster bootstrap tren phien -> khoang tin cay 95% + p-value.
  4. Them kiem dinh paired-t o cap seed de doi chieu (chi mang tinh tham khao khi it seed).

Chay:
    python -m scripts.significance --ref full --others gru4rec_re,narm_re,srgnn_off,tagnn_off \
        --seeds 42,43,44,45,46 --k 20
"""
import argparse
import csv
import os

import numpy as np

from src.training.metrics import per_session_sums, session_cluster_bootstrap, paired_t_seed_level


def load_hits(results_dir, prefix, tag, seeds, k, metric):
    """Tra ve (hits_trung_binh_qua_seed [N], session [N], targets [N], hits_theo_seed [S, N])."""
    per_seed, session, targets = [], None, None
    for seed in seeds:
        path = os.path.join(results_dir, '%s_%s_seed%d' % (prefix, tag, seed), 'test_eval.npz')
        d = np.load(path)
        ranks = d['ranks'].astype(np.float64)
        hit = (ranks <= k).astype(np.float64)
        if metric == 'mrr':
            hit = hit / ranks
        per_seed.append(hit)
        if session is None:
            session, targets = d['session'], d['targets']
        else:   # moi seed phai danh gia dung cung 1 tap mau, cung thu tu
            assert np.array_equal(session, d['session']), 'session lech giua cac seed: ' + tag
    stacked = np.stack(per_seed)
    return stacked.mean(0), session, targets, stacked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', default='results')
    ap.add_argument('--prefix', default='retailrocket')
    ap.add_argument('--ref', default='full', help='tag mo hinh tham chieu')
    ap.add_argument('--others', required=True, help='cac tag so sanh, phan cach bang dau phay')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--metric', default='recall', choices=['recall', 'mrr'])
    ap.add_argument('--bootstraps', type=int, default=2000)
    ap.add_argument('--out', default='report/significance_session_level.csv')
    a = ap.parse_args()

    seeds = [int(x) for x in a.seeds.split(',') if x.strip()]
    ref_hit, ref_sess, ref_targets, ref_by_seed = load_hits(
        a.results_dir, a.prefix, a.ref, seeds, a.k, a.metric)

    rows = []
    print('%-16s %9s %9s %9s %22s %10s %10s' % (
        'mo hinh', 'ref', 'other', 'delta', 'CI95 (phien)', 'p_boot', 'p_t_seed'))
    for tag in [t.strip() for t in a.others.split(',') if t.strip()]:
        hit, sess, targets, by_seed = load_hits(
            a.results_dir, a.prefix, tag, seeds, a.k, a.metric)
        assert np.array_equal(ref_sess, sess) and np.array_equal(ref_targets, targets), \
            'tap mau test cua %s khac %s -> khong so sanh cap duoc' % (tag, a.ref)

        sums, counts = per_session_sums(ref_hit - hit, ref_sess)
        res = session_cluster_bootstrap(sums, counts, a.bootstraps)
        # doi chieu cap seed: metric trung binh moi seed
        p_t = paired_t_seed_level(ref_by_seed.mean(1), by_seed.mean(1))
        row = {'ref': a.ref, 'other': tag, 'metric': '%s@%d' % (a.metric, a.k),
               'mean_ref': float(ref_hit.mean()), 'mean_other': float(hit.mean()),
               'num_sessions': int(len(counts)), 'num_samples': int(counts.sum()),
               'p_paired_t_seed': p_t, **res}
        rows.append(row)
        print('%-16s %9.4f %9.4f %+9.4f [%+.4f, %+.4f] %10.4f %10.4f' % (
            tag, row['mean_ref'], row['mean_other'], res['delta'],
            res['ci_low'], res['ci_high'], res['p_value'], p_t))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('Da luu:', a.out)
    print('Phien la don vi lay mau: n_phien = %d (khong phai %d tien to)' % (
        rows[0]['num_sessions'], rows[0]['num_samples']))


if __name__ == '__main__':
    main()
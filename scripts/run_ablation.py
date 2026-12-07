"""
run_ablation.py - Chay Ablation Study (Bang 4-8) tren nhieu seed.

Chay:
    python -m scripts.run_ablation --seeds 42,43,44,45,46

Ket qua:
    results/ablation/
    ├── ablation_results.json      <- bang ket qua day du
    ├── ablation_table.csv         <- bang mean ± std
    └── retailrocket_<variant>_seed<seed>/  <- tung lan chay
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

# 9 bien the ablation (theo Muc 4.5.1)
VARIANTS = [
    ('full',              []),                          # model day du
    ('w/o_gumbel_prune',  ['--edge_mode', 'none']),     # tat cat tia canh
    ('random_prune',      ['--edge_mode', 'random']),   # cat ngau nhien
    ('w/o_skeleton',      ['--no_skeleton']),           # khong bao ve canh quan trong
    ('w/o_temporal_decay',['--no_decay']),              # tat suy giam thoi gian
    ('w/o_transition',    ['--no_transition']),         # tat embedding chuyen tiep
    ('w/o_debias',        ['--no_debias']),             # tat Logit Adjustment
    ('w/o_behavior_loss', ['--no_behavior_loss']),      # tat loss phu
    ('w/o_sparse',        ['--no_sparse']),             # tat sparse loss
]


def run_one(variant_name, variant_args, seed, data_dir, out_dir,
            max_epochs, max_train_batches, max_eval_batches):
    """Chay 1 bien the voi 1 seed, tra ve ket qua tu result.json."""
    tag = 'abl_' + variant_name
    save_dir = os.path.join(out_dir, 'retailrocket_%s_seed%d' % (tag, seed))
    result_path = os.path.join(save_dir, 'result.json')

    # neu da co ket qua, bo qua
    if os.path.exists(result_path):
        with open(result_path, encoding='utf-8') as f:
            result = json.load(f)
        print("  [SKIP] %s seed=%d (da co)" % (tag, seed))
        return result

    cmd = [
        sys.executable, '-m', 'src.training.train',
        '--data_dir', data_dir,
        '--out_dir', out_dir,
        '--tag', tag,
        '--seed', str(seed),
        '--epochs', str(max_epochs),
    ] + variant_args

    if max_train_batches:
        cmd.extend(['--max_train_batches', str(max_train_batches)])
    if max_eval_batches:
        cmd.extend(['--max_eval_batches', str(max_eval_batches)])

    print("\n>>> Chay: %s" % ' '.join(cmd))
    start = time.time()
    ret = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    elapsed = time.time() - start

    if ret.returncode != 0:
        print("  [FAIL] %s seed=%d (%.0fs)" % (tag, seed, elapsed))
        return None

    if not os.path.exists(result_path):
        print("  [FAIL] %s seed=%d khong sinh result.json" % (tag, seed))
        return None

    with open(result_path, encoding='utf-8') as f:
        result = json.load(f)
    test = result.get('test', {})
    overall = test.get('overall', {})
    print("  [OK] %s seed=%d: Recall@20=%.4f MRR@20=%.4f NDCG@20=%.4f (%.0fs)"
          % (tag, seed, overall.get('Recall@20', 0.0),
             overall.get('MRR@20', 0.0), overall.get('NDCG@20', 0.0), elapsed))
    return result


def aggregate_results(results_by_variant, seeds):
    """Tong hop mean ± std qua cac seed."""
    table = []
    for variant_name, _ in VARIANTS:
        if variant_name not in results_by_variant:
            continue
        variant_results = results_by_variant[variant_name]

        recalls, mrrs, ndcgs, ips = [], [], [], []
        for seed in seeds:
            if seed not in variant_results:
                continue
            r = variant_results[seed]
            overall = r.get('test', {}).get('overall', {})
            recalls.append(overall.get('Recall@20', 0.0))
            mrrs.append(overall.get('MRR@20', 0.0))
            ndcgs.append(overall.get('NDCG@20', 0.0))
            ips.append(r.get('test', {}).get('ips_recall@20', 0.0))

        if not recalls:
            continue
        table.append({
            'variant': variant_name,
            'num_seeds': len(recalls),
            'recall20_mean': float(np.mean(recalls)),
            'recall20_std': float(np.std(recalls, ddof=1)) if len(recalls) > 1 else 0.0,
            'mrr20_mean': float(np.mean(mrrs)),
            'mrr20_std': float(np.std(mrrs, ddof=1)) if len(mrrs) > 1 else 0.0,
            'ndcg20_mean': float(np.mean(ndcgs)),
            'ndcg20_std': float(np.std(ndcgs, ddof=1)) if len(ndcgs) > 1 else 0.0,
            'ips20_mean': float(np.mean(ips)),
            'ips20_std': float(np.std(ips, ddof=1)) if len(ips) > 1 else 0.0,
        })
    return table


def print_table(table):
    """In bang mean ± std ra terminal."""
    print("\n" + "=" * 100)
    print("KET QUA ABLATION STUDY (mean ± std qua cac seed)")
    print("=" * 100)
    print("%-22s %-6s %-20s %-20s %-20s %-20s"
          % ('Bien the', '#seed', 'Recall@20', 'MRR@20', 'NDCG@20', 'IPS-Recall@20'))
    print("-" * 100)
    for row in table:
        print("%-22s %-6d %.4f ± %.4f    %.4f ± %.4f    %.4f ± %.4f    %.4f ± %.4f"
              % (row['variant'], row['num_seeds'],
                 row['recall20_mean'], row['recall20_std'],
                 row['mrr20_mean'], row['mrr20_std'],
                 row['ndcg20_mean'], row['ndcg20_std'],
                 row['ips20_mean'], row['ips20_std']))
    print("=" * 100)


def write_csv(path, table):
    """Ghi bang ra CSV."""
    import csv
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            'variant', 'num_seeds',
            'recall20_mean', 'recall20_std',
            'mrr20_mean', 'mrr20_std',
            'ndcg20_mean', 'ndcg20_std',
            'ips20_mean', 'ips20_std',
        ])
        for row in table:
            writer.writerow([
                row['variant'], row['num_seeds'],
                row['recall20_mean'], row['recall20_std'],
                row['mrr20_mean'], row['mrr20_std'],
                row['ndcg20_mean'], row['ndcg20_std'],
                row['ips20_mean'], row['ips20_std'],
            ])
    print("Da luu:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/processed/retailrocket')
    parser.add_argument('--out_dir', default='results/ablation')
    parser.add_argument('--seeds', default='42,43,44,45,46',
                        help='danh sach seed, phan cach bang dau phay')
    parser.add_argument('--max_epochs', type=int, default=60)
    parser.add_argument('--max_train_batches', type=int, default=0)
    parser.add_argument('--max_eval_batches', type=int, default=0)
    parser.add_argument('--only', default=None,
                        help='chi chay bien the nay (vd: full)')
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    print("Ablation Study: %d bien the x %d seed = %d lan chay"
          % (len(VARIANTS), len(seeds), len(VARIANTS) * len(seeds)))
    print("Seeds:", seeds)

    os.makedirs(args.out_dir, exist_ok=True)

    # chay tung bien the
    results_by_variant = {}
    start_time = time.time()
    for variant_name, variant_args in VARIANTS:
        if args.only and variant_name != args.only:
            continue
        print("\n" + "=" * 80)
        print("BIEN THE: %s" % variant_name)
        print("=" * 80)
        results_by_variant[variant_name] = {}
        for seed in seeds:
            result = run_one(
                variant_name, variant_args, seed, args.data_dir, args.out_dir,
                args.max_epochs, args.max_train_batches, args.max_eval_batches)
            if result is not None:
                results_by_variant[variant_name][seed] = result

    total_time = time.time() - start_time

    # tong hop
    table = aggregate_results(results_by_variant, seeds)
    print_table(table)

    # luu ket qua
    results_path = os.path.join(args.out_dir, 'ablation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump({
            'seeds': seeds,
            'variants': [v[0] for v in VARIANTS],
            'total_time_seconds': total_time,
            'table': table,
            'raw_results': {
                variant: {str(seed): r for seed, r in results.items()}
                for variant, results in results_by_variant.items()
            },
        }, f, indent=2, ensure_ascii=False)
    print("\nDa luu:", results_path)

    csv_path = os.path.join(args.out_dir, 'ablation_table.csv')
    write_csv(csv_path, table)

    print("\nTong thoi gian: %.1f phut" % (total_time / 60))


if __name__ == '__main__':
    main()
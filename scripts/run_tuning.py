"""
run_tuning.py - Tu dong chay Grid Search 14 cau hinh sieu tham so chuan khoa hoc.
- Co tinh doi xung quanh diem neo.
- Bao phu cac tham so dac thu cua C2BAG-SIGL (mp_layers, rho_target, behavior_loss_weight).
- Tuyet doi chi dung tap Validation de chon tham so.
- Tu dong luu bo tham so tot nhat ra file 'best_hp.json'.
"""
import argparse
import json
import os
import subprocess
import sys
import time

# BO 14 CAU HINH SIEU THAM SO
GRID_CONFIGS = [
    # 1. Diem neo mac dinh (Anchor / Default)
    {'tag': 'hp_default',       'args': {}},

    # 2. Toc do hoc (Doi xung 2 phia quanh 1e-3)
    {'tag': 'hp_lr5e-4',        'args': {'lr': '0.0005'}},
    {'tag': 'hp_lr2e-3',        'args': {'lr': '0.002'}},

    # 3. Kich thuoc vector an (Doi xung 2 phia quanh 128)
    {'tag': 'hp_dmodel64',      'args': {'d_model': '64'}},
    {'tag': 'hp_dmodel256',     'args': {'d_model': '256'}},

    # 4. Do sau mang GNN (Phuc vu phan tich Over-smoothing K=1 vs K=2)
    {'tag': 'hp_layers2',       'args': {'mp_layers': '2'}},

    # 5. Ty le dieu chuan Dropout (Doi xung 2 phia quanh 0.2)
    {'tag': 'hp_drop0.1',       'args': {'dropout': '0.1'}},
    {'tag': 'hp_drop0.3',       'args': {'dropout': '0.3'}},

    # 6. Ty le giu canh muc tieu rho_target (Doi xung 2 phia quanh 0.4)
    {'tag': 'hp_rho0.2',        'args': {'rho_target': '0.2'}},
    {'tag': 'hp_rho0.6',        'args': {'rho_target': '0.6'}},

    # 7. Hang ma tran song tuyen tinh sampler_rank (Doi xung quanh 16)
    {'tag': 'hp_rank8',         'args': {'sampler_rank': '8'}},
    {'tag': 'hp_rank32',        'args': {'sampler_rank': '32'}},

    # 8. Trong so ham mat mat hanh vi phu tro (Doi xung quanh 0.1)
    {'tag': 'hp_beh0.05',       'args': {'behavior_loss_weight': '0.05'}},
    {'tag': 'hp_beh0.2',        'args': {'behavior_loss_weight': '0.2'}},
]


def config_to_cli_args(config):
    """Chuyen dict tham so thanh list doi so dong lenh."""
    args = []
    for k, v in config['args'].items():
        args.extend([f'--{k}', str(v)])
    return args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', default='42', help='Danh sach seed, phan cach bang dau phay')
    parser.add_argument('--max_epochs', type=int, default=60, help='So epoch toi da')
    parser.add_argument('--out_dir', default='results/tuning', help='Thu muc luu ket qua')
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"BAT DAU GRID SEARCH: {len(GRID_CONFIGS)} cau hinh x {len(seeds)} seed")
    
    results = []
    start_time = time.time()

    for i, config in enumerate(GRID_CONFIGS, 1):
        tag = config['tag']
        cli_args = config_to_cli_args(config)
        val_recalls, best_epochs = [], []

        for seed in seeds:
            # Duong dan luu ket qua
            result_path = os.path.join(args.out_dir, f'retailrocket_{tag}_seed{seed}', 'result.json')
            
            # Neu da co ket qua thi bo qua
            if os.path.exists(result_path):
                print(f"[{i}/{len(GRID_CONFIGS)}] [SKIP] {tag} seed={seed} (da co ket qua)")
            else:
                print(f"\n[{i}/{len(GRID_CONFIGS)}] Dang chay: {tag} | seed={seed}")
                print(f"  Tham so: {config['args'] if config['args'] else 'Mac dinh'}")
                
                cmd = [
                    sys.executable, '-m', 'src.training.train',
                    '--out_dir', args.out_dir,
                    '--tag', tag,
                    '--seed', str(seed),
                    '--epochs', str(args.max_epochs),
                ] + cli_args
                
                ret = subprocess.run(cmd)
                if ret.returncode != 0:
                    print(f"  [FAIL] Loi khi chay {tag} seed={seed}")
                    continue

            # Doc ket qua
            if os.path.exists(result_path):
                with open(result_path, encoding='utf-8') as f:
                    res = json.load(f)
                val_recalls.append(res.get('best_val_recall20', 0.0))
                best_epochs.append(res.get('best_epoch', -1))

        # Tong hop qua cac seed
        if val_recalls:
            mean_val = sum(val_recalls) / len(val_recalls)
            results.append({
                'tag': tag,
                'args': config['args'],
                'val_recall20': mean_val,
                'best_epochs': best_epochs,
            })
            print(f"  -> Val Recall@20 (TB {len(val_recalls)} seed): {mean_val:.4f}")

    if not results:
        print("\nKhong co ket qua nao duoc ghi nhan.")
        return

    # Sap xep va in bang xep hang
    print("KET QUA GRID SEARCH (Sap xep theo Val Recall@20)")
    results.sort(key=lambda x: x['val_recall20'], reverse=True)

    print(f"{'Hang':<5} | {'Tag':<20} | {'Val Recall@20':<15} | {'Best Epoch':<15} | {'Tham so thay doi'}")
    for i, r in enumerate(results, 1):
        args_str = str(r['args']) if r['args'] else "Mac dinh"
        print(f"{i:<5} | {r['tag']:<20} | {r['val_recall20']:<15.4f} | {str(r['best_epochs']):<15} | {args_str}")

    # In cau hinh tot nhat
    best = results[0]
    print("=> BO SIEU THAM SO TOT NHAT (THEO VALIDATION):")
    print(f"   Tag: {best['tag']}")
    print(f"   Val Recall@20: {best['val_recall20']:.4f}")
    print(f"   Tham so: {best['args'] if best['args'] else 'Mac dinh'}")
    print(f"   Tong thoi gian: {(time.time() - start_time) / 60:.1f} phut")

    # 1. Luu bang xep hang ra file JSON
    out_json = os.path.join(args.out_dir, 'grid_search_results.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 2. Luu bo tham so tot nhat ra file rieng de dung cho Train chinh
    best_hp_path = 'best_hp.json'
    with open(best_hp_path, 'w') as f:
        json.dump(best['args'], f, indent=2)

    print(f"\nDa luu ket qua chi tiet vao: {out_json}")
    print(f"Da luu bo tham so tot nhat vao: {best_hp_path}")


if __name__ == '__main__':
    main()
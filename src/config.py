"""
config.py - noi tap trung TOAN BO hang so va sieu tham so.
Doi chieu bao cao: Bang 3-4 (cau hinh sieu tham so).

Muon doi tham so thi doi o day hoac truyen qua dong lenh, vi du:
    python -m src.training.train --epochs 60 --seed 42
"""
import argparse

# Quy uoc ID (Muc 3.9.2, Bang 3-1)
PAD_ID = 0          # token dem
UNK_ID = 1          # item la (khong nam trong tu vung Train)
FIRST_ITEM_ID = 2   # item that bat dau tu ID 2
NUM_BEHAVIORS = 3   # 0 = view, 1 = addtocart, 2 = transaction
SELF_ID = 3         # nhan hanh vi rieng cho canh tu noi (self-loop)
NUM_BEHAVIORS_WITH_SELF = 4
BEHAVIOR_NAMES = ['view', 'addtocart', 'transaction']
PROTECTED_BEHAVIORS = [1, 2]   # hanh vi duoc bao ve o Skeleton Mask (CT 7)
TIME_SCALE = 60.0   # giay -> phut (CT 4)


def get_args(argv=None):
    parser = argparse.ArgumentParser()

    # duong dan / chay
    parser.add_argument('--data_dir', default='data/processed/retailrocket')
    parser.add_argument('--out_dir', default='results')
    parser.add_argument('--tag', default='full',
                        help='ten cau hinh, dung dat ten thu muc ket qua')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto', help='auto | cpu | cuda')

    # huan luyen (Bang 3-4)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--num_neg', type=int, default=500,
                        help='so mau am N_neg (CT 43-45)')
    parser.add_argument('--max_len', type=int, default=50,
                        help='so su kien toi da cua tien to')
    parser.add_argument('--max_train_batches', type=int, default=0,
                        help='>0: chay thu nhanh')
    parser.add_argument('--max_eval_batches', type=int, default=0,
                        help='>0: chay thu nhanh')

    # kich thuoc mo hinh
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--d_behavior', type=int, default=64)
    parser.add_argument('--d_pos', type=int, default=32)
    parser.add_argument('--d_transition', type=int, default=16)
    parser.add_argument('--sampler_rank', type=int, default=16,
                        help='hang r cua bilinear (CT 16)')
    parser.add_argument('--num_buckets', type=int, default=16)
    parser.add_argument('--mp_layers', type=int, default=1,
                        help='so tang truyen thong diep K')
    parser.add_argument('--init_beta', type=float, default=0.1)
    parser.add_argument('--last_node_weight', type=float, default=0.5,
                        help='omega_last (CT 40)')

    # cat tia canh (Muc 3.5)
    parser.add_argument('--edge_mode', default='learned',
                        choices=['learned', 'none', 'random'])
    parser.add_argument('--rho_target', type=float, default=0.4)
    parser.add_argument('--lambda_sparse', type=float, default=0.01)
    parser.add_argument('--init_tau', type=float, default=1.0)
    parser.add_argument('--min_tau', type=float, default=0.2)
    parser.add_argument('--threshold', type=float, default=0.5)

    # tham so bo sung cua edge sampler va loss
    parser.add_argument('--max_delta_t', type=float, default=30.0,
                        help='nguong toi da (phut) de chia bucket thoi gian')
    parser.add_argument('--init_keep_bias', type=float, default=2.0,
                        help='bias khoi tao cua edge sampler (giu canh luc dau)')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='nhiet do sampled softmax')

    # Primal-Dual (Muc 3.5.3)
    parser.add_argument('--primal_dual', action='store_true', default=True,
                        help='bat Primal-Dual (mac dinh: bat)')
    parser.add_argument('--no_primal_dual', action='store_true',
                        help='tat Primal-Dual (dung lambda co dinh)')
    parser.add_argument('--eta_lambda', type=float, default=0.01,
                        help='toc do cap nhat lambda (dual ascent)')
    parser.add_argument('--sparse_tol', type=float, default=1e-3,
                        help='nguong dung cua Primal-Dual')
    parser.add_argument('--lambda_max', type=float, default=1.0,
                        help='tran tren cua lambda')

    # khu thien lech do pho bien (Muc 3.7.3)
    parser.add_argument('--train_gamma', type=float, default=1.0)
    parser.add_argument('--test_gamma', type=float, default=0.0,
                        help='gamma_test > 0 de debias that su khi suy luan')
    parser.add_argument('--freq_eps', type=float, default=1.0)
    parser.add_argument('--behavior_loss_weight', type=float, default=0.1)

    # danh gia bo sung
    parser.add_argument('--eval_gamma_extra', type=float, default=0.5,
                        help='gamma_test bo sung de danh gia doi chung (0 = tat)')

    # cong tac ablation (Muc 3.9.5)
    parser.add_argument('--no_decay', action='store_true')
    parser.add_argument('--no_transition', action='store_true')
    parser.add_argument('--no_skeleton', action='store_true')
    parser.add_argument('--no_debias', action='store_true')
    parser.add_argument('--no_sparse', action='store_true')
    parser.add_argument('--no_behavior_loss', action='store_true')

    args = parser.parse_args(argv)

    # ap dung cong tac ablation len tham so
    if args.no_debias:
        args.train_gamma = 0.0
        args.test_gamma = 0.0
        args.eval_gamma_extra = 0.0
    if args.no_sparse:
        args.lambda_sparse = 0.0
        args.primal_dual = False
    if args.no_behavior_loss:
        args.behavior_loss_weight = 0.0
    if args.no_primal_dual:
        args.primal_dual = False
    return args
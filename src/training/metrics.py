"""
_metrics.py - Cac do do danh gia (Muc 3.9.3) va kiem dinh thong ke.

Moi mau test chi can 1 so: THU HANG (rank) cua item dung trong danh sach
xep hang toan bo item. Tu rank tinh ra Recall, MRR, NDCG, IPS ma khong
can giu ma tran diem [N, V].

Kiem dinh thong ke duoc thuc hien o CAP DO SEED: moi seed cho 1 gia tri
Recall@20 trung binh, tap hop nhieu seed thanh cac cap gia tri, roi moi
kiem dinh. Cach nay tranh gia dinh doc lap sai khi nhieu tien to duoc cat
ra tu cung mot phien (cac mau test khong doc lap tuyen tinh voi nhau).
"""
import numpy as np

K_VALUES = (5, 10, 15, 20, 25, 30, 35)


# 1. Metric tu rank
def metrics_from_ranks(ranks, k_values=K_VALUES):
    """Tra ve dict Recall@K, MRR@K, NDCG@K tu mang ranks (1-indexed)."""
    rank_array = np.asarray(ranks, dtype=np.float64)
    results = {}
    for k in k_values:
        if rank_array.size == 0:
            results['Recall@%d' % k] = 0.0
            results['MRR@%d' % k] = 0.0
            results['NDCG@%d' % k] = 0.0
            continue
        hit_mask = (rank_array <= k).astype(np.float64)
        results['Recall@%d' % k] = float(hit_mask.mean())
        results['MRR@%d' % k] = float((hit_mask / rank_array).mean())
        results['NDCG@%d' % k] = float((hit_mask / np.log2(rank_array + 1)).mean())
    return results


def hit_vector(ranks, k=20):
    """Vector 0/1 [N]: item muc tieu co nam trong top-K hay khong."""
    return (np.asarray(ranks) <= k).astype(np.float64)


def head_tail_masks(item_freq, head_ratio=0.1, num_special_ids=2):
    """
    Head = head_ratio item pho bien nhat (theo tan suat nhan Train).
    Tail = phan con lai. PAD va UNK khong thuoc nhom nao.
    """
    freq_array = np.asarray(item_freq, dtype=np.float64)
    real_item_ids = np.arange(num_special_ids, len(freq_array))
    sorted_by_freq = real_item_ids[np.argsort(-freq_array[real_item_ids], kind='stable')]
    num_head = max(1, int(len(real_item_ids) * head_ratio))

    is_head = np.zeros(len(freq_array), dtype=bool)
    is_head[sorted_by_freq[:num_head]] = True

    is_tail = np.zeros(len(freq_array), dtype=bool)
    is_tail[sorted_by_freq[num_head:]] = True
    return is_head, is_tail


def ips_recall(ranks, targets, item_freq, k=20, min_propensity=1e-3):
    """
    IPS-Recall@K: moi lan trung chia cho xac suat xuat hien (propensity)
    cua item dung. Item hiem trung se duoc tinh diem cao hon.
    min_propensity tranh chia cho so qua nho.
    """
    freq_array = np.asarray(item_freq, dtype=np.float64)
    propensity = np.clip(freq_array / max(freq_array.sum(), 1.0), min_propensity, None)
    hit_mask = (np.asarray(ranks) <= k).astype(np.float64)
    return float((hit_mask / propensity[np.asarray(targets)]).mean())


def mean_std(values, delta_degrees=1):
    """Tra ve (mean, std) cua list gia tri. std=0 neu chi co 1 phan tu."""
    value_array = np.asarray(values, dtype=np.float64)
    if value_array.size == 0:
        return float('nan'), float('nan')
    mean_value = float(value_array.mean())
    std_value = float(value_array.std(ddof=delta_degrees)) if value_array.size > 1 else 0.0
    return mean_value, std_value


# 2. Kiem dinh thong ke o cap do seed
def wilcoxon_seed_level(recall_a, recall_b):
    """
    Kiem dinh Wilcoxon o cap do seed.

    Tham so:
        recall_a, recall_b: list Recall@20 cua tung seed (vd [0.25, 0.26, 0.24]).
    Tra ve:
        p-value (float). Tra ve nan neu it hon 2 seed hoac 2 ben lech so seed.
    """
    from scipy import stats
    array_a = np.asarray(recall_a, dtype=np.float64)
    array_b = np.asarray(recall_b, dtype=np.float64)
    if array_a.size < 2 or array_b.size < 2:
        return float('nan')
    if array_a.size != array_b.size:
        raise ValueError("So seed 2 ben phai bang nhau: %d vs %d"
                         % (array_a.size, array_b.size))
    diff = array_a - array_b
    non_zero_diff = diff[diff != 0]
    if non_zero_diff.size == 0:
        return 1.0
    try:
        return float(stats.wilcoxon(non_zero_diff).pvalue)
    except ValueError:
        return 1.0


def paired_t_seed_level(recall_a, recall_b):
    """Paired t-test o cap do seed (bo sung cho Wilcoxon khi it seed)."""
    from scipy import stats
    array_a = np.asarray(recall_a, dtype=np.float64)
    array_b = np.asarray(recall_b, dtype=np.float64)
    if array_a.size < 2 or array_a.size != array_b.size:
        return float('nan')
    return float(stats.ttest_rel(array_a, array_b).pvalue)


def bootstrap_ci_seed_level(recall_a, recall_b, num_bootstraps=2000, seed=0):
    """
    Khoang tin cay 95% bootstrap cua hieu (a - b) o cap do seed.
    Tra ve (low, high). Tra ve (nan, nan) neu it hon 2 seed.
    """
    random_generator = np.random.default_rng(seed)
    array_a = np.asarray(recall_a, dtype=np.float64)
    array_b = np.asarray(recall_b, dtype=np.float64)
    if array_a.size < 2 or array_a.size != array_b.size:
        return float('nan'), float('nan')
    diff = array_a - array_b
    n = diff.size
    boot_means = np.array([
        diff[random_generator.integers(0, n, n)].mean()
        for _ in range(num_bootstraps)
    ])
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def significance_table(recall_reference, recall_other, num_bootstraps=2000, seed=0):
    """
    Tong hop ket qua kiem dinh giua 2 bo seed.
    Tra ve dict gom mean, delta, p-value, khoang tin cay, ket luan y nghia.
    """
    mean_ref, _ = mean_std(recall_reference)
    mean_other, _ = mean_std(recall_other)
    p_wilcoxon = wilcoxon_seed_level(recall_reference, recall_other)
    p_paired_t = paired_t_seed_level(recall_reference, recall_other)
    ci_low, ci_high = bootstrap_ci_seed_level(
        recall_reference, recall_other, num_bootstraps, seed)

    is_significant = (
        (p_wilcoxon == p_wilcoxon)
        and (p_wilcoxon < 0.05)
        and (ci_low > 0 or ci_high < 0)
    )
    return {
        'mean_reference': mean_ref,
        'mean_other': mean_other,
        'delta': mean_ref - mean_other,
        'p_wilcoxon': p_wilcoxon,
        'p_paired_t': p_paired_t,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'is_significant': bool(is_significant),
    }
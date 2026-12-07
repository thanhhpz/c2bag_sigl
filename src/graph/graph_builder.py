"""
graph_builder.py - Chuyen 1 tien to phien thanh do thi su kien (Muc 3.3, CT 4-7).

Y tuong:
    - Moi SU KIEN la 1 nut (cung item xuat hien 2 lan = 2 nut).
    - Canh chi di tu qua khu -> tuong lai (src < dst) nen la DAG.
    - Moi nut co them 1 canh tu noi (self-loop).
    - Noi MOI cap (i < j) -> canh 0 -> j da co san, khong can shortcut rieng.
"""
import numpy as np

from src.config import SELF_ID, NUM_BEHAVIORS_WITH_SELF


def make_protected_lookup(protected_ids):
    """Bang tra: hanh vi nao duoc bao ve. Vd [F, T, T, F] (view, cart, transaction, self)."""
    lut = np.zeros(NUM_BEHAVIORS_WITH_SELF, dtype=bool)
    for b in protected_ids:
        lut[b] = True
    return lut


def build_graph(items, behs, times, protected_lut, time_scale):
    """
    items, behs, times: mang numpy cua 1 tien to (da sap theo thoi gian).
    Tra ve dict mang numpy. E = so canh = t(t-1)/2 (chuyen tiep) + t (self-loop).
    """
    t = len(items)
    items = items.astype(np.int64)
    behs = behs.astype(np.int64)
    times = times.astype(np.float64)

    #  canh chuyen tiep: moi cap (src < dst) 
    # tril_indices(t, k=-1) tra ve (hang, cot) voi hang > cot -> dst = hang, src = cot
    dst, src = np.tril_indices(t, k=-1)
    dst = dst.astype(np.int64)
    src = src.astype(np.int64)

    #  canh tu noi: nut k noi vao chinh no 
    idx = np.arange(t, dtype=np.int64)
    all_src = np.concatenate([src, idx])
    all_dst = np.concatenate([dst, idx])
    n_trans = len(src)

    # hanh vi 2 dau canh. Canh tu noi: dau dich mang nhan SELF rieng
    beh_src = np.concatenate([behs[src], behs])
    beh_dst = np.concatenate([behs[dst], np.full(t, SELF_ID, dtype=np.int64)])

    # CT (4): khoang cach thoi gian (doi sang phut, khong am)
    dt = np.concatenate([np.maximum((times[dst] - times[src]) / time_scale, 0.0),
                         np.zeros(t)])
    # CT (5): khoang cach vi tri tuong doi j - i (self-loop = 0)
    rel = np.concatenate([dst - src, np.zeros(t, dtype=np.int64)])
    # CT (6): khoang cach tu nut dich toi cuoi tien to
    dist_end = (t - 1) - all_dst

    # CT (7): Skeleton Mask - canh tu noi hoac canh dinh toi hanh vi quan trong thi luon giu
    is_self = np.concatenate([np.zeros(n_trans, dtype=bool), np.ones(t, dtype=bool)])
    skeleton = is_self | protected_lut[beh_src] | protected_lut[beh_dst]

    return {
        'node_items': items,
        'node_behs': behs,
        'node_pos': idx,
        'edge_index': np.stack([all_src, all_dst]),   # hang 0 = nguon, hang 1 = dich
        'edge_beh_src': beh_src,
        'edge_beh_dst': beh_dst,
        'edge_dt': dt.astype(np.float32),
        'edge_rel': rel,
        'edge_dist_end': dist_end,
        'edge_skeleton': skeleton,
        'num_nodes': t,
    }
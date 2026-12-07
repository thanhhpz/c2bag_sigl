"""
dataset.py - Lay mau tu file pkl va gop nhieu do thi thanh 1 batch (Muc 3.8.5).

SessionDataset : moi mau = (tien to, nhan).
GraphCollate   : dung do thi cho tung mau roi dan chung thanh 1 do thi lon.

Cach gop batch:
    Mau A co 3 nut (id 0,1,2), mau B co 4 nut (id 0,1,2,3).
    Sau khi gop: A giu id 0,1,2; B duoc cong offset 3 -> id 3,4,5,6.
    batch_vector cho biet moi nut thuoc mau nao: [0,0,0,1,1,1,1].
    last_node_idx cho biet nut cuoi cua tung mau: [2, 6].
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from src.graph.graph_builder import build_graph


class SessionDataset(Dataset):
    def __init__(self, split, max_len):
        self.d = split
        self.max_len = max_len

    def __len__(self):
        return len(self.d['sample_t'])

    def __getitem__(self, i):
        d = self.d
        k = d['sample_session'][i]      # mau thuoc phien thu k
        t = d['sample_t'][i]            # nhan la su kien thu t cua phien
        begin = d['offsets'][k]

        first = begin + max(0, t - self.max_len)   # chi lay toi da max_len su kien gan nhat
        last = begin + t                           # tien to = [first, last), nhan = last
        times = d['times'][first:last]
        return {
            'items': d['items'][first:last],
            'behs': d['behs'][first:last],
            'times': times - times[0],             # giay ke tu su kien dau (tranh so qua lon)
            'target_item': int(d['items'][last]),
            'target_beh': int(d['behs'][last]),
        }


class GraphCollate:
    """Dung class (khong dung ham long) de DataLoader chay duoc ca tren Windows."""

    def __init__(self, protected_lut, time_scale):
        self.protected_lut = protected_lut
        self.time_scale = time_scale

    def __call__(self, batch):
        graphs = [build_graph(s['items'], s['behs'], s['times'],
                              self.protected_lut, self.time_scale) for s in batch]

        # offset: nut dau tien cua moi mau nam o vi tri nao trong do thi lon
        n_nodes = np.array([g['num_nodes'] for g in graphs], dtype=np.int64)
        offsets = np.cumsum(n_nodes) - n_nodes

        def cat(key):
            return np.concatenate([g[key] for g in graphs])

        edge_index = np.concatenate(
            [g['edge_index'] + off for g, off in zip(graphs, offsets)], axis=1)

        L = lambda x: torch.as_tensor(x, dtype=torch.long)
        graph = {
            'node_items': L(cat('node_items')),
            'node_behs': L(cat('node_behs')),
            'node_pos': L(cat('node_pos')),
            'edge_index': L(edge_index),
            'edge_beh_src': L(cat('edge_beh_src')),
            'edge_beh_dst': L(cat('edge_beh_dst')),
            'edge_dt': torch.as_tensor(cat('edge_dt'), dtype=torch.float32),
            'edge_rel': L(cat('edge_rel')),
            'edge_dist_end': L(cat('edge_dist_end')),
            'edge_skeleton': torch.as_tensor(cat('edge_skeleton'), dtype=torch.bool),
            'batch_vector': torch.repeat_interleave(torch.arange(len(batch)), L(n_nodes)),
            'last_node_idx': L(offsets + n_nodes - 1),
            'num_sessions': len(batch),
        }
        return {
            'graph': graph,
            'target_item': L([s['target_item'] for s in batch]),
            'target_beh': L([s['target_beh'] for s in batch]),
        }
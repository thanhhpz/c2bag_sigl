"""
preprocess_retailrocket.py - Tien xu ly RetailRocket (Muc 3.9.2).

Chay:
    python -m src.preprocessing.preprocess_retailrocket \
        --input data/raw/retailrocket/events.csv \
        --out_dir data/processed/retailrocket

Cac buoc:
    1. Doc events.csv, doi hanh vi sang so (view 0, addtocart 1, transaction 2)
    2. Tach phien: doi nguoi dung hoac cach nhau > gap_seconds (mac dinh 1800s)
    3. Gop trung lap CHI KHI giong het ngay lien truoc (cung item VA cung hanh vi)
       -> giu duoc chuoi view -> cart -> purchase tren cung item
    4. Bo phien ngan (< min_length)
    5. Chia Train/Val/Test: mac dinh cat cung theo thoi gian (phien vat moc bi loai);
       hoac chia theo user neu bat --user_disjoint
    6. Xay tu vung tren Train, tao mau tien to, tinh item_freq

Ty le mau bi loai vi nhan la UNK duoc in ro de theo doi. Tuy chon --keep_unk
giu lai cac mau nay de chay thi nghiem doi chung.
"""
import argparse
import csv
import json
import os
import pickle

import numpy as np

from src.config import UNK_ID, FIRST_ITEM_ID

EVENT_TO_BEHAVIOR = {'view': 0, 'addtocart': 1, 'transaction': 2}


# buoc 1
def read_events(path, max_rows=0):
    """Doc events.csv, tra ve list (user_id, timestamp_seconds, row_id, item_id, behavior)."""
    events = []
    with open(path, 'r') as file_handle:
        for row_id, row in enumerate(csv.DictReader(file_handle)):
            if max_rows and row_id >= max_rows:
                break
            behavior = EVENT_TO_BEHAVIOR.get(row['event'])
            if behavior is None:
                continue
            # timestamp goc la mili-giay -> doi ra giay
            events.append((
                int(row['visitorid']),
                int(row['timestamp']) // 1000,
                row_id,
                int(row['itemid']),
                behavior,
            ))
    events.sort()
    return events


# buoc 2 + 3
def split_sessions(events, gap_seconds):
    """
    Tach phien + gop trung lap lien tiep.
    Tra ve list dict: user_id, item_ids, behaviors, timestamps.
    """
    sessions = []
    current_session = None
    for user_id, timestamp, _, item_id, behavior in events:
        is_new_session = (
            current_session is None
            or user_id != current_session['user_id']
            or timestamp - current_session['timestamps'][-1] > gap_seconds
        )
        if is_new_session:
            current_session = {
                'user_id': user_id,
                'item_ids': [],
                'behaviors': [],
                'timestamps': [],
            }
            sessions.append(current_session)

        # bo ban ghi neu giong het ban ghi ngay truoc (F5 tai lai trang)
        # chi ap dung cho cap lien tiep -> giu chuoi view -> cart -> purchase
        last_item = current_session['item_ids'][-1] if current_session['item_ids'] else None
        last_behavior = current_session['behaviors'][-1] if current_session['behaviors'] else None
        if last_item == item_id and last_behavior == behavior:
            continue

        current_session['item_ids'].append(item_id)
        current_session['behaviors'].append(behavior)
        current_session['timestamps'].append(timestamp)
    return sessions


# buoc 5a
def split_by_time(sessions, train_ratio, val_ratio):
    """
    Cat cung theo thoi gian. Phien vat qua moc bi loai de tranh ro ri thoi gian.
    Tra ve (train_sessions, val_sessions, test_sessions, num_dropped, cut_times).
    """
    end_times = np.sort(np.array([s['timestamps'][-1] for s in sessions]))
    total = len(end_times)
    cut_train_val = end_times[int(train_ratio * total)]
    cut_val_test = end_times[int((train_ratio + val_ratio) * total)]

    train_sessions, val_sessions, test_sessions = [], [], []
    num_dropped = 0
    for session in sessions:
        start_time = session['timestamps'][0]
        end_time = session['timestamps'][-1]
        if end_time < cut_train_val:
            train_sessions.append(session)
        elif start_time >= cut_train_val and end_time < cut_val_test:
            val_sessions.append(session)
        elif start_time >= cut_val_test:
            test_sessions.append(session)
        else:
            num_dropped += 1    # phien vat qua moc -> bo
    return (train_sessions, val_sessions, test_sessions,
            num_dropped, (int(cut_train_val), int(cut_val_test)))


# buoc 5b
def split_by_user(sessions, train_ratio, val_ratio, seed=42):
    """
    Chia theo USER: moi user_id chi thuoc dung 1 tap.
    Dung lam thi nghiem doi chung de do muc do ro ri thong tin nguoi dung.
    """
    random_generator = np.random.default_rng(seed)
    user_ids = sorted(set(s['user_id'] for s in sessions))
    random_generator.shuffle(user_ids)
    total_users = len(user_ids)
    num_train = int(train_ratio * total_users)
    num_val = int(val_ratio * total_users)

    train_users = set(user_ids[:num_train])
    val_users = set(user_ids[num_train:num_train + num_val])
    test_users = set(user_ids[num_train + num_val:])

    train_sessions = [s for s in sessions if s['user_id'] in train_users]
    val_sessions = [s for s in sessions if s['user_id'] in val_users]
    test_sessions = [s for s in sessions if s['user_id'] in test_users]
    return train_sessions, val_sessions, test_sessions, 0, None


# buoc 6
def build_vocab(train_sessions, min_item_freq):
    """Tu vung CHI tu Train. Item xuat hien >= min_item_freq moi duoc giu."""
    item_counts = {}
    for session in train_sessions:
        for item_id in session['item_ids']:
            item_counts[item_id] = item_counts.get(item_id, 0) + 1

    kept_items = sorted(
        [item for item, count in item_counts.items() if count >= min_item_freq],
        key=lambda item: (-item_counts[item], item),
    )
    item_to_id = {raw_item: FIRST_ITEM_ID + idx for idx, raw_item in enumerate(kept_items)}
    return item_to_id, kept_items


def build_split(sessions, item_to_id, max_length, keep_unk=False):
    """
    Gom cac phien thanh mang phang + danh sach mau (session_index, target_position).
    keep_unk=True: giu ca mau co nhan UNK (phuc vu thi nghiem doi chung).
    """
    item_ids_flat, behaviors_flat, timestamps_flat = [], [], []
    offsets, lengths, user_ids = [], [], []
    sample_session, sample_t, sample_repeat = [], [], []
    num_samples_before_unk = 0
    current_offset = 0

    for session_index, session in enumerate(sessions):
        item_sequence = [item_to_id.get(item, UNK_ID) for item in session['item_ids']]
        session_length = len(item_sequence)

        offsets.append(current_offset)
        lengths.append(session_length)
        user_ids.append(session['user_id'])
        item_ids_flat.extend(item_sequence)
        behaviors_flat.extend(session['behaviors'])
        timestamps_flat.extend(session['timestamps'])

        # phien n su kien -> mau t = 2..n-1
        for t in range(2, session_length):
            num_samples_before_unk += 1
            if item_sequence[t] == UNK_ID and not keep_unk:
                continue
            prefix_window = item_sequence[max(0, t - max_length):t]
            sample_session.append(session_index)
            sample_t.append(t)
            sample_repeat.append(item_sequence[t] in prefix_window)
        current_offset += session_length

    return {
        'items': np.array(item_ids_flat, dtype=np.int32),
        'behs': np.array(behaviors_flat, dtype=np.int8),
        'times': np.array(timestamps_flat, dtype=np.int64),
        'offsets': np.array(offsets, dtype=np.int64),
        'lengths': np.array(lengths, dtype=np.int32),
        'users': np.array(user_ids, dtype=np.int64),
        'sample_session': np.array(sample_session, dtype=np.int32),
        'sample_t': np.array(sample_t, dtype=np.int32),
        'sample_repeat': np.array(sample_repeat, dtype=bool),
        'n_before_unk': num_samples_before_unk,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/raw/retailrocket/events.csv')
    parser.add_argument('--out_dir', default='data/processed/retailrocket')
    parser.add_argument('--gap', type=int, default=1800, help='nguong tach phien (giay)')
    parser.add_argument('--min_len', type=int, default=3)
    parser.add_argument('--min_item_freq', type=int, default=5)
    parser.add_argument('--max_len', type=int, default=50)
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--nrows', type=int, default=0, help='>0: chi doc N dong dau')
    parser.add_argument('--keep_unk', action='store_true',
                        help='giu mau co nhan UNK (mac dinh: loai)')
    parser.add_argument('--user_disjoint', action='store_true',
                        help='chia theo user thay vi cat cung theo thoi gian')
    parser.add_argument('--seed', type=int, default=42, help='seed cho user_disjoint')
    args = parser.parse_args()

    stats = {}
    events = read_events(args.input, args.nrows)
    stats['raw_events'] = len(events)

    sessions = split_sessions(events, args.gap)
    stats['sessions_after_split'] = len(sessions)
    stats['events_after_dedup'] = sum(len(s['item_ids']) for s in sessions)

    sessions = [s for s in sessions if len(s['item_ids']) >= args.min_len]
    stats['sessions_after_min_len'] = len(sessions)

    # ---- chia tap ----
    if args.user_disjoint:
        train_sessions, val_sessions, test_sessions, num_dropped, cut_times = split_by_user(
            sessions, args.train_ratio, args.val_ratio, seed=args.seed)
        stats['split_mode'] = 'user_disjoint'
    else:
        train_sessions, val_sessions, test_sessions, num_dropped, cut_times = split_by_time(
            sessions, args.train_ratio, args.val_ratio)
        stats['split_mode'] = 'temporal_cut'
    stats['sessions_dropped_crossing_cut'] = num_dropped
    stats['cut_times'] = cut_times

    item_to_id, kept_items = build_vocab(train_sessions, args.min_item_freq)
    num_items = FIRST_ITEM_ID + len(kept_items)
    stats['num_items'] = num_items
    stats['keep_unk'] = bool(args.keep_unk)

    splits = {}
    for split_name, session_list in (
        ('train', train_sessions), ('val', val_sessions), ('test', test_sessions)):
        splits[split_name] = build_split(
            session_list, item_to_id, args.max_len, keep_unk=args.keep_unk)

    # item_freq: dem tren NHAN cua Train (CT 42), khong dem tren tien to
    train_split = splits['train']
    label_positions = (train_split['offsets'][train_split['sample_session']]
                       + train_split['sample_t'])
    train_labels = train_split['items'][label_positions]
    item_freq = np.bincount(train_labels, minlength=num_items).astype(np.float32)

    # ---- kiem tra thoi gian (chi khi cat cung theo thoi gian) ----
    if not args.user_disjoint:
        def time_span(session_list):
            start = min(s['timestamps'][0] for s in session_list)
            end = max(s['timestamps'][-1] for s in session_list)
            return start, end
        assert time_span(train_sessions)[1] < time_span(val_sessions)[0], \
            'Train chong lan Val'
        assert time_span(val_sessions)[1] < time_span(test_sessions)[0], \
            'Val chong lan Test'

    for split_name, split_data in splits.items():
        label_pos = (split_data['offsets'][split_data['sample_session']]
                     + split_data['sample_t'])
        labels = split_data['items'][label_pos]
        if not args.keep_unk:
            assert (labels != UNK_ID).all(), split_name + ': con nhan UNK'

    # ti le phien Test co user da xuat hien o Train
    train_users = set(splits['train']['users'].tolist())
    test_users = splits['test']['users']
    if len(test_users) > 0:
        overlap = float(np.mean([user in train_users for user in test_users.tolist()]))
    else:
        overlap = 0.0
    stats['test_sessions_with_user_in_train'] = overlap

    # thong ke tung tap
    for split_name, split_data in splits.items():
        num_samples_after = len(split_data['sample_t'])
        num_samples_before = max(1, split_data['n_before_unk'])
        stats[split_name] = {
            'sessions': len(split_data['lengths']),
            'events': len(split_data['items']),
            'samples': num_samples_after,
            'samples_before_unk_filter': int(split_data['n_before_unk']),
            'dropped_unk_ratio': 1 - num_samples_after / num_samples_before,
            'repeat_ratio': (float(split_data['sample_repeat'].mean())
                             if num_samples_after else 0.0),
        }

    os.makedirs(args.out_dir, exist_ok=True)
    for split_name, split_data in splits.items():
        with open(os.path.join(args.out_dir, split_name + '.pkl'), 'wb') as file_handle:
            pickle.dump(split_data, file_handle)

    meta = {
        'num_items': num_items,
        'item_freq': item_freq,
        'vocab_raw_ids': kept_items,
        'max_len': args.max_len,
        'keep_unk': bool(args.keep_unk),
        'split_mode': stats['split_mode'],
    }
    with open(os.path.join(args.out_dir, 'meta.pkl'), 'wb') as file_handle:
        pickle.dump(meta, file_handle)
    with open(os.path.join(args.out_dir, 'stats.json'), 'w') as file_handle:
        json.dump(stats, file_handle, indent=2)

    print(json.dumps(stats, indent=2))

    # ---- in ty le loai UNK de theo doi ----
    print('\n' + '=' * 60)
    print('TY LE MAU BI LOAI VI NHAN LA <UNK>')
    print('=' * 60)
    for split_name in ('train', 'val', 'test'):
        split_stats = stats[split_name]
        ratio = split_stats['dropped_unk_ratio']
        num_before = split_stats['samples_before_unk_filter']
        num_after = split_stats['samples']
        print('  %-5s: %.2f%% (%d/%d mau bi loai)'
              % (split_name, ratio * 100, num_before - num_after, num_before))
        if ratio > 0.2:
            print('    CANH BAO: ty le UNK > 20%% -> co the lam thoi phong metric!')
    print('=' * 60)


if __name__ == '__main__':
    main()
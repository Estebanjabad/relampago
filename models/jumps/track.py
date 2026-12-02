"""Generic causal cell tracker (same rules as relampago_objects.build_objects), for any flash set.

Every covered minute m, the flashes of the last `window_min` minutes (ending at the end of m) are grouped into
connected clusters (link distance `link_km`). Each cluster inherits the id of the previous-minute cell with which it
shares the most flashes (splits: only the largest part keeps the id; merges: the largest contributor's id).

Returns one row per (minute, cell) with
  n_1m      flashes in minute m in the cell
  n_win     flashes in the window
  cx, cy    centroid of the current-minute flashes (window flashes if none this minute)
  spread_km rms spread of window flashes
  merged    a second previous cell contributed >= MERGE_FRAC of the shared flashes this minute
  new       the cell has no predecessor this minute (birth or split-off part)
and per-flash labels for the flashes' own minute.
"""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

MIN = 60_000_000_000
MERGE_FRAC = 0.2


def track(t_ns, x, y, minutes, window_min, link_km, on_window=None):
    """on_window(m_ns, flash_indices, labels): optional hook called every minute with the window's flashes (indices
    into the caller's arrays) and their cell ids."""
    order = np.argsort(t_ns, kind='stable')
    t_ns, x, y = t_ns[order], x[order], y[order]
    m_ns = pd.DatetimeIndex(minutes).asi8
    prev_label, prev_minute, next_id = {}, None, 0
    rows, flash_label = [], np.full(len(t_ns), -1, np.int64)
    for m in m_ns:
        end = m + MIN
        a, b = np.searchsorted(t_ns, end - window_min * MIN), np.searchsorted(t_ns, end)
        if prev_minute is None or m - prev_minute != MIN:
            prev_label = {}
        prev_minute = m
        if b == a:
            prev_label = {}
            continue
        idx = np.arange(a, b)
        pts = np.column_stack([x[idx], y[idx]])
        pairs = cKDTree(pts).query_pairs(link_km, output_type='ndarray')
        n = len(idx)
        if len(pairs):
            adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            _, comp = connected_components(adj, directed=False)
        else:
            comp = np.arange(n)
        ncomp = comp.max() + 1
        votes = {}
        for j, fi in enumerate(idx):
            pid = prev_label.get(fi)
            if pid is not None:
                d = votes.setdefault(comp[j], {})
                d[pid] = d.get(pid, 0) + 1
        claims = sorted(((cnt, c, pid) for c, d in votes.items() for pid, cnt in d.items()), reverse=True)
        cid, used = {}, set()
        for cnt, c, pid in claims:
            if c not in cid and pid not in used:
                cid[c] = pid; used.add(pid)
        merged = np.zeros(ncomp, bool)
        for c, d in votes.items():
            if len(d) > 1:
                tot = sum(d.values()); second = sorted(d.values())[-2]
                merged[c] = second >= MERGE_FRAC * tot
        new = np.array([c not in cid for c in range(ncomp)])
        for c in range(ncomp):
            if c not in cid:
                cid[c] = next_id; next_id += 1
        lab_c = np.array([cid[c] for c in range(ncomp)])
        labels = lab_c[comp]
        prev_label = dict(zip(idx, labels))
        if on_window is not None:
            on_window(m, order[idx], labels)
        cur = t_ns[idx] >= m
        flash_label[idx[cur]] = labels[cur]
        df = pd.DataFrame({'comp': comp, 'cur': cur, 'x': pts[:, 0], 'y': pts[:, 1]})
        g = df.groupby('comp')
        st = pd.DataFrame({'n_1m': g['cur'].sum(), 'n_win': g.size(),
                           'spread_km': np.sqrt(g['x'].var().fillna(0) + g['y'].var().fillna(0)),
                           'wx': g['x'].mean(), 'wy': g['y'].mean()})
        dc = df[df.cur].groupby('comp')[['x', 'y']].mean()
        st['cx'] = dc['x'].reindex(st.index).fillna(st.wx); st['cy'] = dc['y'].reindex(st.index).fillna(st.wy)
        st['cell'] = lab_c[st.index]; st['merged'] = merged[st.index]; st['new'] = new[st.index]
        st['time_ns'] = m
        rows.append(st.drop(columns=['wx', 'wy']).reset_index(drop=True))
    C = pd.concat(rows, ignore_index=True)
    C['time'] = pd.to_datetime(C.time_ns, utc=True)
    lab = np.empty_like(flash_label); lab[order] = flash_label
    return C, lab

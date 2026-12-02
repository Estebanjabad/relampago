"""Tracker with pluggable flash clustering, for the clustering comparison (cluster_compare.py).

Same causal scheme as track.py: every covered minute m, the flashes of the last `window_min` minutes are clustered, and
each cluster gets a track id. Two id modes:
  votes  as track.py: a cluster inherits the id of the previous-minute cell sharing most of its flashes (largest part
         keeps the id at a split, largest contributor at a merge). With Link() this reproduces track.py exactly.
  peaks  ids follow the clusters' density peaks (tobac/TITAN style): current peaks are matched one-to-one to the tracks
         of the last `memory` minutes by distance (Hungarian, <= match_km); a track may skip up to `memory`-1 minutes
         (its rate series then has a gap and the jump history restarts). merged = a track that ended this minute
         contributed >= MERGE_FRAC of the cluster's window flashes.
Segmenters return (labels 0..k-1 per window flash, peak position per cluster (k, 2)).
  Link(link_km)                               connected components (single linkage)
  Peaks(link_km, sigma_km, sep_km, min_n, min_frac)  link clusters split at peaks of the smoothed flash density
                                               (1-km grid, Gaussian sigma, peaks >= sep_km apart, watershed); a basin
                                               must hold >= max(min_n, min_frac * cluster flashes) or its peak is removed
  Hdb(link_km, mcs)                           HDBSCAN inside each link cluster (min_cluster_size mcs); noise joins the
                                               nearest clustered flash within link_km
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from sklearn.cluster import HDBSCAN

MIN = 60_000_000_000
MERGE_FRAC = 0.2


def link_components(pts, link_km):
    n = len(pts)
    pairs = cKDTree(pts).query_pairs(link_km, output_type='ndarray')
    if len(pairs) == 0:
        return np.arange(n)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(adj, directed=False)[1]


def _groups(comp):
    order = np.argsort(comp, kind='stable')
    cuts = np.flatnonzero(np.diff(comp[order])) + 1
    return np.split(order, cuts)


def _centroids(pts, lab):
    k = lab.max() + 1
    n = np.bincount(lab, minlength=k)
    return np.column_stack([np.bincount(lab, pts[:, 0], k) / n, np.bincount(lab, pts[:, 1], k) / n])


class Link:
    def __init__(self, link_km):
        self.link_km = link_km

    def __call__(self, pts):
        lab = link_components(pts, self.link_km)
        return lab, _centroids(pts, lab)


class Peaks:
    def __init__(self, link_km, sigma_km, sep_km, min_n, min_frac, res_km=1.0):
        self.link_km, self.sigma, self.sep, self.min_n, self.min_frac, self.res = link_km, sigma_km, sep_km, min_n, min_frac, res_km

    def split(self, p):
        """p: flashes of one link cluster -> (labels, peak positions)."""
        n = len(p)
        thr = max(self.min_n, self.min_frac * n)
        if n < 2 * thr:
            return np.zeros(n, int), p.mean(0)[None]
        pad = 3 * self.sigma
        lo = p.min(0) - pad
        ix = ((p - lo) / self.res).astype(int)
        shape = tuple(ix.max(0) + int(np.ceil(pad / self.res)) + 1)
        H = np.zeros(shape)
        np.add.at(H, (ix[:, 0], ix[:, 1]), 1.0)
        Dn = gaussian_filter(H, self.sigma / self.res, mode='constant')
        pk = peak_local_max(Dn, min_distance=max(1, int(round(self.sep / self.res))), exclude_border=False)
        while len(pk) > 1:
            markers = np.zeros(shape, int)
            markers[pk[:, 0], pk[:, 1]] = np.arange(1, len(pk) + 1)
            W = watershed(-Dn, markers)
            lab = W[ix[:, 0], ix[:, 1]] - 1
            cnt = np.bincount(lab, minlength=len(pk))
            if cnt.min() >= thr:
                return lab, lo + (pk + 0.5) * self.res
            pk = np.delete(pk, np.argmin(cnt), axis=0)
        if len(pk) == 1:
            return np.zeros(n, int), (lo + (pk + 0.5) * self.res)
        return np.zeros(n, int), p.mean(0)[None]

    def __call__(self, pts):
        comp = link_components(pts, self.link_km)
        lab = np.empty(len(pts), int); peaks = []; nxt = 0
        for ii in _groups(comp):
            l, pk = self.split(pts[ii])
            lab[ii] = l + nxt; nxt += len(pk); peaks.append(pk)
        return lab, np.vstack(peaks)


class Hdb:
    def __init__(self, link_km, mcs):
        self.link_km, self.mcs = link_km, mcs

    def split(self, p):
        n = len(p)
        if n < 2 * self.mcs:
            return np.zeros(n, int)
        lab = HDBSCAN(min_cluster_size=self.mcs, min_samples=self.mcs, copy=True).fit_predict(p)
        if lab.max() < 0:
            return np.zeros(n, int)
        noise = lab < 0
        if noise.any():
            d, j = cKDTree(p[~noise]).query(p[noise], distance_upper_bound=self.link_km)
            ok = np.isfinite(d)
            fill = np.full(noise.sum(), -1)
            fill[ok] = lab[~noise][j[ok]]
            # noise far from every cluster: its own link components
            if (~ok).any():
                sub = link_components(p[noise][~ok], self.link_km)
                fill[~ok] = lab.max() + 1 + sub
            lab[noise] = fill
        _, lab = np.unique(lab, return_inverse=True)
        return lab

    def __call__(self, pts):
        comp = link_components(pts, self.link_km)
        lab = np.empty(len(pts), int); nxt = 0
        for ii in _groups(comp):
            l = self.split(pts[ii])
            lab[ii] = l + nxt; nxt += l.max() + 1
        return lab, _centroids(pts, lab)


def track(t_ns, x, y, minutes, window_min, segment, mode='votes', match_km=6.0, memory=3, id0=0, on_window=None):
    """t_ns must be sorted. Returns (cell table, own-minute flash labels with -1 = not covered)."""
    m_ns = pd.DatetimeIndex(minutes).asi8 if not isinstance(minutes, np.ndarray) else minutes
    prev_label, prev_minute, next_id = {}, None, id0
    tracks = {}   # peaks mode: id -> (x, y, last minute ns)
    rows, flash_label = [], np.full(len(t_ns), -1, np.int64)
    for m in m_ns:
        end = m + MIN
        a, b = np.searchsorted(t_ns, end - window_min * MIN), np.searchsorted(t_ns, end)
        if prev_minute is None or m - prev_minute != MIN:
            prev_label = {}; tracks = {}
        prev_minute = m
        if b == a:
            prev_label = {}; tracks = {}
            continue
        idx = np.arange(a, b)
        pts = np.column_stack([x[idx], y[idx]])
        comp, peaks = segment(pts)
        ncomp = comp.max() + 1
        votes = {}
        for j, fi in enumerate(idx):
            pid = prev_label.get(fi)
            if pid is not None:
                d = votes.setdefault(comp[j], {})
                d[pid] = d.get(pid, 0) + 1
        cid = {}
        if mode == 'votes':
            claims = sorted(((cnt, c, pid) for c, d in votes.items() for pid, cnt in d.items()), reverse=True)
            used = set()
            for cnt, c, pid in claims:
                if c not in cid and pid not in used:
                    cid[c] = pid; used.add(pid)
            merged = np.zeros(ncomp, bool)
            for c, d in votes.items():
                if len(d) > 1:
                    tot = sum(d.values()); second = sorted(d.values())[-2]
                    merged[c] = second >= MERGE_FRAC * tot
        else:
            live = [(tid, tx, ty) for tid, (tx, ty, tm) in tracks.items() if m - tm <= memory * MIN]
            if live:
                tp = np.array([[tx, ty] for _, tx, ty in live])
                cost = np.hypot(tp[:, None, 0] - peaks[None, :, 0], tp[:, None, 1] - peaks[None, :, 1])
                big = cost > match_km
                r, c = linear_sum_assignment(np.where(big, 1e6, cost))
                for i, j in zip(r, c):
                    if not big[i, j]:
                        cid[j] = live[i][0]
            matched = set(cid.values())
            last = {tid for tid, (_, _, tm) in tracks.items() if tm == m - MIN}
            merged = np.zeros(ncomp, bool)
            for c, d in votes.items():
                tot = sum(d.values())
                merged[c] = any(cnt >= MERGE_FRAC * tot for pid, cnt in d.items()
                                if pid != cid.get(c) and pid in last and pid not in matched)
        new = np.array([c not in cid for c in range(ncomp)])
        for c in range(ncomp):
            if c not in cid:
                cid[c] = next_id; next_id += 1
        lab_c = np.array([cid[c] for c in range(ncomp)])
        labels = lab_c[comp]
        prev_label = dict(zip(idx, labels))
        if mode != 'votes':
            for c in range(ncomp):
                tracks[lab_c[c]] = (peaks[c, 0], peaks[c, 1], m)
            tracks = {k: v for k, v in tracks.items() if m - v[2] < memory * MIN}
        if on_window is not None:
            on_window(m, idx, labels)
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
    C = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return C, flash_label

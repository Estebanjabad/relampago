"""Causal storm objects from GLM flashes, LMA truth per object, and per-object-minute features.

Objects
  Every covered minute m, the GLM flashes of the last WINDOW_MIN minutes (ending at the end of m) are grouped into
  connected clusters: two flashes are linked when they are within LINK_KM. Each cluster is matched to the clusters of
  the previous minute through the flashes they share, which gives persistent object ids:
    - the cluster sharing the most flashes with an object of minute m-1 inherits that object's id
    - a split: only the part sharing the most flashes keeps the id, other parts get new ids
    - a merge: the merged cluster keeps the id of the part contributing most shared flashes
  Only flashes up to the end of m are used, so the objects are causal.

LMA truth
  Each LMA flash in minute m goes to the object whose GLM flash (in the window) is nearest, if within ASSIGN_KM.
  Otherwise it is 'background' (LMA lightning with no GLM object nearby).
"""
import os

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import relampago_lib as R

WINDOW_MIN = 10
LINK_KM = float(os.environ.get('RELAMPAGO_LINK_KM', 12.0))   # env override for the object-size test (2026-12-01)
# Opt-in segmentation (2026-12-02, models/jumps radar test): RELAMPAGO_OBJ_SEG=peaks splits each linked cluster at peaks
# of the smoothed GLM flash density (models/jumps/track2.Peaks: 1-km grid, sigma 3 km, peaks >= 8 km apart, basins
# >= max(5, 10%) flashes). These match RMA1 radar cells better (ARI 0.65 vs 0.45 for plain linking).
OBJ_SEG = os.environ.get('RELAMPAGO_OBJ_SEG', 'link')
_SEGMENT = None
if OBJ_SEG == 'peaks':
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent / 'models' / 'jumps'))
    import track2 as _T2
    _SEGMENT = _T2.Peaks(LINK_KM, 3.0, 8.0, 5, 0.1)
elif OBJ_SEG != 'link':
    raise ValueError(f'RELAMPAGO_OBJ_SEG={OBJ_SEG}')
ASSIGN_KM = 15.0
GLM_OBJECT_RADIUS_KM = 115.0      # GLM flashes used to build objects (a bit beyond the 100-km LMA circle)
MIN = 60_000_000_000


def _xy(lat, lon):
    y = (np.asarray(lat) - R.CENTER_LAT) * R.KM_PER_DEG
    x = (np.asarray(lon) - R.CENTER_LON) * R.KM_PER_DEG * np.cos(np.radians(R.CENTER_LAT))
    return x, y


def build_objects(minutes, keep_members=False):
    """Returns (glm, lma, rows): flashes with coordinates, and one row per (minute, object) with GLM + LMA stats.
    keep_members=True also returns a 4th table: one row per (minute, object, member flash) for the 10-min window,
    with `flash` = row index into the returned glm table."""
    glm = pd.read_parquet(R.CLEAN / 'glm_clean.parquet')
    glm = glm[glm.distance_km <= GLM_OBJECT_RADIUS_KM].sort_values('time').reset_index(drop=True)
    lma = pd.read_parquet(R.CLEAN / 'lma_clean.parquet')
    lma = lma[lma.distance_km <= R.RADIUS_KM].sort_values('time').reset_index(drop=True)
    glm['x'], glm['y'] = _xy(glm.flash_lat, glm.flash_lon)
    lma['x'], lma['y'] = _xy(lma.ctr_lat, lma.ctr_lon)
    gns = glm.time.astype('int64').to_numpy(); lns = lma.time.astype('int64').to_numpy()
    gxy = glm[['x', 'y']].to_numpy(); lxy = lma[['x', 'y']].to_numpy()
    in100 = (glm.distance_km <= R.RADIUS_KM).to_numpy()

    m_ns = pd.DatetimeIndex(minutes).asi8
    prev_label = {}            # flash index -> object id, for the previous minute
    prev_minute = None
    next_id = 0
    rows = []
    members = []
    lma_obj = np.full(len(lma), -1, dtype=np.int64)   # object id per LMA flash (-1 = background / not covered)
    lma_dist = np.full(len(lma), np.nan)
    for m in m_ns:
        end = m + MIN
        a, b = np.searchsorted(gns, end - WINDOW_MIN * MIN), np.searchsorted(gns, end)
        la, lb = np.searchsorted(lns, m), np.searchsorted(lns, end)
        consecutive = prev_minute is not None and m - prev_minute == MIN
        if not consecutive:
            prev_label = {}
        prev_minute = m
        if b == a:
            prev_label = {}
            continue
        idx = np.arange(a, b)
        tree = cKDTree(gxy[idx])
        pairs = tree.query_pairs(LINK_KM, output_type='ndarray')
        n = len(idx)
        if _SEGMENT is not None:
            comp = _SEGMENT(gxy[idx])[0]
        elif len(pairs):
            adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            _, comp = connected_components(adj, directed=False)
        else:
            comp = np.arange(n)
        # match clusters to previous ids by shared flashes
        ncomp = comp.max() + 1
        votes = {}
        for j, fi in enumerate(idx):
            pid = prev_label.get(fi)
            if pid is not None:
                votes.setdefault(comp[j], {}).setdefault(pid, 0)
                votes[comp[j]][pid] += 1
        claims = sorted(((cnt, c, pid) for c, d in votes.items() for pid, cnt in d.items()), reverse=True)
        cid, used = {}, set()
        for cnt, c, pid in claims:
            if c not in cid and pid not in used:
                cid[c] = pid; used.add(pid)
        for c in range(ncomp):
            if c not in cid:
                cid[c] = next_id; next_id += 1
        labels = np.array([cid[c] for c in comp])
        prev_label = dict(zip(idx, labels))
        if keep_members:
            members.append((np.full(len(idx), m, dtype=np.int64), labels.astype(np.int64), idx.astype(np.int64)))
        # LMA assignment for flashes in minute m
        if lb > la:
            d, j = tree.query(lxy[la:lb], distance_upper_bound=ASSIGN_KM)
            hit = np.isfinite(d)
            lma_obj[la:lb][hit] = labels[j[hit]]
            lma_dist[la:lb][hit] = d[hit]
            lma_obj[la:lb][~hit] = -2              # covered minute, no object nearby -> background
        # per-object stats for this minute
        cur = gns[idx] >= m                        # flashes in the current minute
        last2 = gns[idx] >= m - MIN
        sub = glm.iloc[idx]
        df = pd.DataFrame({'obj': labels, 'cur': cur & in100[idx], 'last2': last2 & in100[idx], 'in100': in100[idx],
                           'area': sub.flash_area_km2.to_numpy(), 'ngroups': sub.n_groups_flash.to_numpy(),
                           'energy': sub.flash_energy.to_numpy(), 'dur': sub.duration_s.to_numpy(),
                           'x': gxy[idx, 0], 'y': gxy[idx, 1], 'dist': sub.distance_km.to_numpy(),
                           'small': (sub.flash_area_km2 < R.SMALL_FLASH_KM2).to_numpy(),
                           'early': gns[idx] < end - 5 * MIN})
        df['logarea'] = np.log(df.area)
        g = df.groupby('obj')
        st = pd.DataFrame({'glm_1m': g['cur'].sum(), 'glm_2m': g['last2'].sum(), 'glm_10m_all': g.size(),
                           'glm_10m': g['in100'].sum(), 'glm_first5': g['early'].sum(),
                           'geo_area': np.exp(g['logarea'].mean()), 'mean_area': g['area'].mean(), 'small_frac': g['small'].mean(),
                           'groups_pf': g['ngroups'].mean(), 'energy_pf': g['energy'].mean(), 'dur_pf': g['dur'].mean(),
                           'cx': g['x'].mean(), 'cy': g['y'].mean(),
                           'spread_km': np.sqrt(g['x'].var().fillna(0) + g['y'].var().fillna(0)),
                           'min_dist': g['dist'].min(), 'mean_dist': g['dist'].mean()})
        st['time_ns'] = m
        rows.append(st.reset_index())
    O = pd.concat(rows, ignore_index=True)
    O['time'] = pd.to_datetime(O.time_ns, utc=True)
    lma['obj'] = lma_obj; lma['obj_dist_km'] = lma_dist
    # LMA target per (minute, object) and background per minute
    lm = lma[lma.obj >= 0].assign(time_ns=lambda d: d.time.astype('int64') // MIN * MIN)
    tgt = lm.groupby(['time_ns', 'obj']).size().rename('lma')
    O = O.merge(tgt, left_on=['time_ns', 'obj'], right_index=True, how='left')
    O['lma'] = O.lma.fillna(0)
    if keep_members:
        M = pd.DataFrame({k: np.concatenate([t[i] for t in members]) for i, k in enumerate(('time_ns', 'obj', 'flash'))})
        return glm, lma, O, M
    return glm, lma, O


def add_object_features(O, T):
    """History per object id, regional context, ABI over the object's footprint, solar angle."""
    O = O.sort_values(['obj', 'time_ns']).reset_index(drop=True)
    O['age_min'] = (O.time_ns - O.groupby('obj').time_ns.transform('min')) / MIN
    O['peak_1m_sofar'] = O.groupby('obj').glm_1m.cummax()
    O['glm_total_sofar'] = O.groupby('obj').glm_1m.cumsum()
    key = O.set_index(['obj', 'time_ns'])
    for lag in (10, 20):
        prev = key.glm_10m_all.reindex(list(zip(O.obj, O.time_ns - lag * MIN))).to_numpy()
        O[f'glm_10m_lag{lag}'] = np.nan_to_num(prev, nan=0.0)
    O['trend_5v5'] = np.log1p(O.glm_10m_all - O.glm_first5) - np.log1p(O.glm_first5)
    O['trend_10v10'] = np.log1p(O.glm_10m_all) - np.log1p(O.glm_10m_lag10)
    O['in100_frac'] = O.glm_10m / O.glm_10m_all
    O['centroid_dist'] = np.hypot(O.cx, O.cy)
    reg = O.groupby('time_ns').agg(n_obj=('obj', 'size'), reg_glm_10m=('glm_10m_all', 'sum'))
    O = O.join(reg, on='time_ns')
    O['share_of_region'] = O.glm_10m_all / O.reg_glm_10m
    O = O.join(_abi_footprint(O), how='left')
    O['solar_zenith'] = R.solar_zenith_deg(O.time)
    # attach CV group / ABI availability from the regional minute table
    meta = T.set_index(T.time.astype('int64'))[['cv_group', 'abi_age_min']]
    O = O.join(meta, on='time_ns')
    return O


def _abi_footprint(O):
    """ABI stats over the 5-km cells under the object (cells within 10 km of its centroid or its spread),
    from the latest scan <= MAX_ABI_AGE_MIN old, and change vs the previous scan for the same footprint."""
    z = np.load(R.ABI_CACHE, allow_pickle=False)
    st = z['times']; valid = z['n_valid'].sum(axis=(1, 2)) > 0
    st = st[valid]
    mn = z['min_tb'][valid].astype(float); nv = z['n_valid'][valid].astype(float)
    c50 = z['n_le_50'][valid].astype(float); c60 = z['n_le_60'][valid].astype(float)
    centers = -R.RADIUS_KM + (np.arange(R.NB) + 0.5) * R.BASE_CELL_KM
    CY, CX = np.meshgrid(centers, centers, indexing='ij')
    end = O.time_ns.to_numpy() + MIN
    pos = np.searchsorted(st, end, side='right') - 1
    age = (end - st[np.clip(pos, 0, None)]) / MIN
    ok = (pos >= 0) & (age <= R.MAX_ABI_AGE_MIN)
    out = np.full((len(O), 7), np.nan)
    rad = np.clip(O.spread_km.to_numpy() * 1.5, 10, 40)
    cx, cy = O.cx.to_numpy(), O.cy.to_numpy()
    for i in np.flatnonzero(ok):
        p = pos[i]
        fp = (CX - cx[i]) ** 2 + (CY - cy[i]) ** 2 <= rad[i] ** 2
        if not fp.any():
            continue
        cells = mn[p][fp]
        if np.all(np.isnan(cells)):
            continue
        out[i, 0] = max(np.nanmin(cells), -90)
        out[i, 1] = np.nanmean(cells)
        n_ = nv[p][fp].sum()
        out[i, 2] = c50[p][fp].sum() / n_ if n_ else np.nan
        out[i, 3] = c60[p][fp].sum() / n_ if n_ else np.nan
        out[i, 4] = np.mean(cells <= -60)
        if p > 0 and 9 <= (st[p] - st[p - 1]) / MIN <= 20:
            prev = mn[p - 1][fp]
            if not np.all(np.isnan(prev)):
                out[i, 5] = out[i, 0] - max(np.nanmin(prev), -90)
                n0 = nv[p - 1][fp].sum()
                out[i, 6] = out[i, 3] - (c60[p - 1][fp].sum() / n0 if n0 else np.nan)
    cols = ['fp_min_tb', 'fp_mean_cell_min_tb', 'fp_cold50', 'fp_cold60', 'fp_cells_le_60', 'fp_d_min_tb', 'fp_d_cold60']
    return pd.DataFrame(out, columns=cols, index=O.index)

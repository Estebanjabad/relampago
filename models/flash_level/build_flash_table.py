"""Strategy 3, step 1: flash-level training table.

Every LMA flash (<= 100 km, covered minute) is attributed to the nearest GLM flash in scaled space-time
(10 km ~ 5 s), among GLM flashes within 30 km and 60 s. Each GLM flash gets k = number of LMA flashes attributed to it
(0 if none). LMA flashes with no GLM flash in reach are 'orphans' (lightning GLM does not see at all) and are counted
per minute. By construction sum(k) + orphans = LMA total, so a model of E[k | flash] plus a model of orphans per minute
gives the regional flash rate.

GLM flash features: own properties (area, energy, groups, events from L2, duration, position), local GLM density in
space-time, ABI at the flash's 5-km cell (latest scan), and the minute-level regional features of the minute table.

python -P models/flash_level/build_flash_table.py <tag>      -> models/cache/<tag>/flashes.parquet, orphans.parquet
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import relampago_lib as R  # noqa: E402

GLM_MAX_KM = 115          # GLM flashes just outside the circle can own LMA flashes inside it
MATCH_KM, MATCH_S = 30.0, 60.0
SCALE_KM, SCALE_S = 10.0, 5.0
MINUTE_COLS = ['glm', 'glm_5m', 'glm_10m', 'glm_30m', 'glm_trend10', 'glm_mean_area_10m', 'glm_small_frac_10m',
               'glm_groups_per_flash_10m', 'glm_conc_10m', 'glm_peak_30m', 'glm_cells_10m_max',
               'abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'abi_cells_min_le_60', 'd_abi_min_tb',
               'd_abi_cold60_frac', 'abi_age_min', 'solar_zenith']


def xy(lat, lon):
    c = np.cos(np.radians(R.CENTER_LAT))
    return (np.asarray(lon, float) - R.CENTER_LON) * R.KM_PER_DEG * c, (np.asarray(lat, float) - R.CENTER_LAT) * R.KM_PER_DEG


def minute_index(times, m_ns):
    ns = times.astype('int64').to_numpy(); fl = ns - ns % 60_000_000_000
    pos = np.searchsorted(m_ns, fl)
    ok = (pos < len(m_ns)) & (m_ns[np.clip(pos, 0, len(m_ns) - 1)] == fl)
    return np.where(ok, pos, -1)


def n_events_from_l2(g):
    """Number of L2 events per GLM flash (join on file_start + flash_id)."""
    hours = sorted(set(g.file_start.dt.strftime('%Y%m%d%H')))
    parts = []
    for h in hours:
        p = ROOT / 'glm_l2' / 'hours' / f'{h}_flashes.parquet'
        if p.exists():
            f = pd.read_parquet(p, columns=['file_start', 'flash_id', 'n_events'])
            if len(f):
                parts.append(f)
    f = pd.concat(parts, ignore_index=True)
    f['file_start'] = f.file_start.dt.tz_convert('UTC').astype('datetime64[ns, UTC]'); f['flash_id'] = f.flash_id.astype('int64')
    m = g[['file_start', 'flash_id']].merge(f.drop_duplicates(['file_start', 'flash_id']), how='left')
    return m.n_events.to_numpy(float)


def local_density(t, x, y, area, radii_km, windows_s):
    """For each flash: number of other GLM flashes within a +-r km square and +-w s (Chebyshev ball in scaled
    space-time), and for the 5 km / 60 s neighbourhood their mean log area."""
    out = {}
    t = t - t.min(); la = np.log(area)
    for r in radii_km:
        for w in windows_s:
            P = np.c_[x / r, y / r, t / w]
            tree = cKDTree(P)
            out[f'n_{r:g}km_{w:g}s'] = tree.query_ball_point(P, 1.0, p=np.inf, return_length=True, workers=-1) - 1.0
            if (r, w) == (radii_km[0], 60):
                nb = tree.query_ball_point(P, 1.0, p=np.inf, workers=-1)
                lens = np.fromiter((len(a) for a in nb), int, len(nb))
                flat = np.fromiter((i for a in nb for i in a), int, lens.sum())
                s = np.add.reduceat(la[flat], np.r_[0, np.cumsum(lens)[:-1]])
                out['mla_nb'] = np.divide(s - la, lens - 1, out=np.full(len(t), np.nan), where=lens > 1)
    return out


def abi_at_flash(tsec_ns, lat, lon):
    """5-km cell ABI features at each flash from the latest scan (<= MAX_ABI_AGE_MIN old) and change vs the previous scan."""
    z = np.load(R.ABI_CACHE, allow_pickle=False)
    st = z['times']; keep = z['n_valid'].sum(axis=(1, 2)) > 0; st = st[keep]
    mn = z['min_tb'][keep].astype(float); sm = z['sum_tb'][keep].astype(float); nv = z['n_valid'][keep].astype(float)
    c60 = z['n_le_60'][keep].astype(float); c40 = z['n_le_40'][keep].astype(float)
    mean = np.divide(sm, nv, out=np.full(sm.shape, np.nan), where=nv > 0); mn[nv == 0] = np.nan
    pad = lambda a, f: np.pad(a, ((0, 0), (2, 2), (2, 2)), constant_values=f)
    mnp, nvp, c60p, c40p = pad(mn, np.nan), pad(nv, 0), pad(c60, 0), pad(c40, 0)
    pos = np.searchsorted(st, tsec_ns, side='right') - 1
    age = (tsec_ns - st[np.clip(pos, 0, None)]) / 6e10
    ok = (pos >= 0) & (age <= R.MAX_ABI_AGE_MIN)
    p = np.clip(pos, 0, None)
    iy, ix = R._xy_cell(lat, lon)
    out = {'abi_cell_min_tb': np.where(ok, mn[p, iy, ix], np.nan), 'abi_cell_mean_tb': np.where(ok, mean[p, iy, ix], np.nan)}
    # 3x3 and 5x5 neighbourhoods (padded index = +2)
    win3 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    win5 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
    m3 = np.fmin.reduce([mnp[p, iy + 2 + a, ix + 2 + b] for a, b in win3])
    n5 = sum(nvp[p, iy + 2 + a, ix + 2 + b] for a, b in win5)
    out['abi_nb3_min_tb'] = np.where(ok, m3, np.nan)
    out['abi_nb5_cold60_frac'] = np.where(ok & (n5 > 0), sum(c60p[p, iy + 2 + a, ix + 2 + b] for a, b in win5) / np.maximum(n5, 1), np.nan)
    out['abi_nb5_cold40_frac'] = np.where(ok & (n5 > 0), sum(c40p[p, iy + 2 + a, ix + 2 + b] for a, b in win5) / np.maximum(n5, 1), np.nan)
    gap = np.where(p > 0, (st[p] - st[np.clip(p - 1, 0, None)]) / 6e10, np.nan)
    okd = ok & (p > 0) & (gap >= 9) & (gap <= 20)
    m3prev = np.fmin.reduce([mnp[np.clip(p - 1, 0, None), iy + 2 + a, ix + 2 + b] for a, b in win3])
    out['abi_d_nb3_min_tb'] = np.where(okd, m3 - m3prev, np.nan)
    return out


def main(tag):
    t0 = time.time()
    cache = ROOT / 'models' / 'cache' / tag
    T = pd.read_parquet(cache / 'minute_table.parquet').reset_index(drop=True)
    m_ns = T.time.astype('int64').to_numpy()
    g = pd.read_parquet(R.CLEAN / 'glm_clean.parquet'); l = pd.read_parquet(R.CLEAN / 'lma_clean.parquet')
    g = g[g.distance_km <= GLM_MAX_KM].sort_values('time').reset_index(drop=True)
    l = l[l.distance_km <= R.RADIUS_KM].sort_values('time').reset_index(drop=True)
    g['m'] = minute_index(g.time, m_ns); l['m'] = minute_index(l.time, m_ns)
    g = g[g.m >= 0].reset_index(drop=True); l = l[l.m >= 0].reset_index(drop=True)
    assert np.bincount(l.m, minlength=len(T)).tolist() == T.lma.tolist(), 'LMA per minute differs from the minute table'
    print(f'GLM flashes (<= {GLM_MAX_KM} km) {len(g)} | LMA flashes {len(l)}')

    gx, gy = xy(g.flash_lat, g.flash_lon); lx, ly = xy(l.ctr_lat, l.ctr_lon)
    gt = g.time.astype('int64').to_numpy() / 1e9; gte = g.time_end.astype('int64').to_numpy() / 1e9
    lt = l.time.astype('int64').to_numpy() / 1e9; lte = lt + l.duration.fillna(0).to_numpy()
    # attribution: nearest GLM flash in (x/10 km, y/10 km, t/5 s) using flash mid-times, then check the hard limits
    tref = gt.min()
    tree = cKDTree(np.c_[gx / SCALE_KM, gy / SCALE_KM, ((gt + gte) / 2 - tref) / SCALE_S])
    dmax = np.hypot(MATCH_KM / SCALE_KM, MATCH_S / SCALE_S)
    _, j = tree.query(np.c_[lx / SCALE_KM, ly / SCALE_KM, ((lt + lte) / 2 - tref) / SCALE_S], k=1, distance_upper_bound=dmax, workers=-1)
    has = j < len(g); jj = np.where(has, j, 0)
    d_km = np.hypot(gx[jj] - lx, gy[jj] - ly)
    gap_s = np.maximum.reduce([np.zeros(len(l)), gt[jj] - lte, lt - gte[jj]])
    has &= (d_km <= MATCH_KM) & (gap_s <= MATCH_S)
    g['k'] = np.bincount(j[has], minlength=len(g)).astype(float)
    l['orphan'] = ~has
    print(f'attributed {has.mean():.3f} of LMA flashes; GLM flashes with k=0: {(g.k == 0).mean():.3f}; mean k {g.k.mean():.2f}')

    # features
    g['x'], g['y'] = gx, gy
    g['log_area'] = np.log(g.flash_area_km2.clip(lower=1))
    g['log_energy'] = np.log(g.flash_energy.clip(lower=1e-16))
    g['n_groups'] = g.n_groups_flash
    g['n_events'] = n_events_from_l2(g)
    g['events_per_group'] = g.n_events / g.n_groups
    g['dur'] = g.duration_s
    g['qflag'] = g.flash_quality_flag
    g['dist'] = g.distance_km
    g['sec_in_min'] = (g.time.astype('int64') % 60_000_000_000) / 1e9
    print(f'n_events matched for {np.isfinite(g.n_events).mean():.4f} of GLM flashes ({time.time() - t0:.0f}s)')
    dens = local_density(gt, gx, gy, g.flash_area_km2.clip(lower=1).to_numpy(), radii_km=(5, 15), windows_s=(10, 60, 300))
    for k, v in dens.items():
        g[k] = v
    print(f'density features done ({time.time() - t0:.0f}s)')
    for k, v in abi_at_flash(g.time.astype('int64').to_numpy(), g.flash_lat.to_numpy(), g.flash_lon.to_numpy()).items():
        g[k] = v
    for c in MINUTE_COLS:
        g['min_' + c] = T[c].to_numpy()[g.m]
    g['cv_group'] = T.cv_group.to_numpy()[g.m]
    g['in100'] = g.distance_km <= R.RADIUS_KM
    keep = ['time', 'm', 'cv_group', 'k', 'in100', 'flash_lat', 'flash_lon'] + \
           [c for c in g.columns if c in ('x', 'y', 'log_area', 'log_energy', 'n_groups', 'n_events', 'events_per_group', 'dur',
                                          'qflag', 'dist', 'sec_in_min') or c.startswith(('n_', 'mla_', 'abi_', 'min_')) and c not in ('n_groups_flash',)]
    keep = list(dict.fromkeys(keep))
    g[keep].to_parquet(cache / 'flashes.parquet')
    O = pd.DataFrame({'time': T.time, 'orphans': np.bincount(l.m[l.orphan], minlength=len(T))})
    O.to_parquet(cache / 'orphans.parquet')
    S = pd.DataFrame({'g': T.cv_group, 'lma': T.lma, 'orph': O.orphans}).groupby('g').sum()
    S['orphan_frac'] = S.orph / S.lma.clip(lower=1)
    print('orphan fraction by storm (>= 5000 LMA):'); print(S[S.lma >= 5000].orphan_frac.round(3).sort_values().to_string())
    print(f'saved {len(g)} flashes x {len(keep)} cols ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main(sys.argv[1])

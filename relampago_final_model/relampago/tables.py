"""Cleaned flashes + ABI summaries -> the model's two input tables (same columns as data/ in this folder).

minutes.parquet  one row per covered UTC minute: time, cv_group, lma, glm, glm_10m, lma_bg, abi_age_min, + regional features
objects.parquet  one row per (minute, storm object): time_ns, obj, trow (row in minutes), cv_group, lma (target),
                 glm_1m, glm_2m and the 50 features

Covered minutes: every minute of the UTC days that have >= MIN_GLM_FLASHES_PER_DAY GLM flashes within RADIUS_KM,
minus LMA unreliable periods (when LMA is used). All features are causal (data up to the end of the minute).
"""
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import config as C
from . import glm as G
from . import lma as L

MIN = C.MIN_NS
FPX = ['fpx_max_wvir', 'fpx_ot2_px', 'fpx_ot2_frac', 'fpx_d0713', 'fpx_d1114', 'fpx_d1315', 'fpx_min_c08', 'fpx_d_max_wvir']
REGX = ['x_log_ot2_px', 'x_max_wvir', 'x_d0713', 'x_d1315']
MIN_COLD = 20          # cold pixels needed before a mean over cold pixels is reported


# ============================================================================ minute table
def coverage_minutes(glm, days, bad=None):
    g100 = glm[glm.distance_km <= C.RADIUS_KM]
    per_day = g100.time.dt.floor('D').value_counts()
    want = pd.DatetimeIndex([pd.Timestamp(d, tz='UTC') for d in days])
    use = per_day[per_day >= C.MIN_GLM_FLASHES_PER_DAY].index
    use = use[use.isin(want)].sort_values()
    minutes = pd.DatetimeIndex(np.concatenate([pd.date_range(d, d + pd.Timedelta(days=1), freq='1min',
                                                             inclusive='left').values for d in use]), tz='UTC')
    keep = np.ones(len(minutes), bool)
    end = G.data_end()                       # days still in progress: stop at the last GLM file
    if end is not None:
        keep &= (minutes + pd.Timedelta(minutes=1)) <= end
    if bad is not None:
        for _, p in bad[bad.status == 'unreliable'].iterrows():     # drop every minute that overlaps an outage
            keep &= ~((minutes < p.end) & (minutes + pd.Timedelta(minutes=1) > p.start))
    return minutes[keep]


def _minute_index(m_ns, times):
    ns = times.astype('int64').to_numpy()
    fl = ns - ns % MIN
    pos = np.searchsorted(m_ns, fl)
    ok = (pos < len(m_ns)) & (m_ns[np.clip(pos, 0, len(m_ns) - 1)] == fl)
    return np.where(ok, pos, -1)


def minute_table(minutes, glm, lma, c13):
    m_ns = minutes.asi8
    T = pd.DataFrame({'time': minutes})
    g100 = glm[glm.distance_km <= C.RADIUS_KM].sort_values('time').reset_index(drop=True)
    gi = _minute_index(m_ns, g100.time)
    T['glm'] = np.bincount(gi[gi >= 0], minlength=len(T))
    if lma is not None:
        li = _minute_index(m_ns, lma.time)
        T['lma'] = np.bincount(li[li >= 0], minlength=len(T))
    else:
        T['lma'] = np.nan
    T['segment'] = np.cumsum(np.r_[True, np.diff(m_ns) != MIN])        # history never crosses a gap
    T['glm_10m'] = T.groupby('segment').glm.transform(lambda s: s.rolling(10, min_periods=1).sum()).to_numpy()
    # latest ABI scan (C13) at or before the end of each minute
    nv = c13['n_valid'].astype(float); valid = nv.sum(axis=(1, 2)) > 0
    st = c13['times'][valid]
    abi_min = np.fmin.reduce(c13['min_tb'][valid].reshape(len(st), -1), axis=1)
    m_end = m_ns + MIN
    pos = np.searchsorted(st, m_end, side='right') - 1
    age = (m_end - st[np.clip(pos, 0, None)]) / 6e10
    use = (pos >= 0) & (age <= C.MAX_ABI_AGE_MIN)
    T['abi_age_min'] = np.where(use, age, np.nan)
    T['abi_min_tb'] = np.where(use, abi_min[np.clip(pos, 0, None)], np.nan)
    return _groups(T)


def _groups(T):
    """Storm groups for cross-validation: convective days (15-15 UTC), joined when a satellite event crosses 15 UTC."""
    T['convective_day'] = (T.time - pd.Timedelta(hours=C.DAY_START_UTC_HOUR)).dt.strftime('%Y-%m-%d')
    T['active'] = (T.glm_10m > 0) | (T.abi_min_tb <= -40)
    act = T.loc[T.active, ['time', 'convective_day']]
    eid = (act.time.diff().dt.total_seconds().div(60) > C.EVENT_GAP_MIN).cumsum()
    days = sorted(T.convective_day.unique()); parent = {d: d for d in days}

    def root(d):
        while parent[d] != d:
            parent[d] = parent[parent[d]]; d = parent[d]
        return d
    for _, ev in act.assign(e=eid).groupby('e'):
        lo, hi = ev.convective_day.min(), ev.convective_day.max()
        for d in [x for x in days if lo < x <= hi]:
            ra, rb = root(lo), root(d)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    T['cv_group'] = T.convective_day.map(root)
    return T


# ============================================================================ storm objects
def build_objects(minutes, glm, lma):
    """Storm objects from GLM flashes of the last WINDOW_MIN minutes (flashes within LINK_KM linked, clusters tracked by
    shared flashes), the LMA target per object, and per-object GLM statistics. Returns (glm, lma, O, members)."""
    glm = glm[glm.distance_km <= C.GLM_OBJECT_RADIUS_KM].sort_values('time').reset_index(drop=True)
    glm['x'], glm['y'] = C.xy_km(glm.flash_lat, glm.flash_lon)
    gns = glm.time.astype('int64').to_numpy(); gxy = glm[['x', 'y']].to_numpy()
    in100 = (glm.distance_km <= C.RADIUS_KM).to_numpy()
    if lma is not None:
        lma = lma[lma.distance_km <= C.RADIUS_KM].sort_values('time').reset_index(drop=True)
        lma['x'], lma['y'] = C.xy_km(lma.ctr_lat, lma.ctr_lon)
        lns = lma.time.astype('int64').to_numpy(); lxy = lma[['x', 'y']].to_numpy()
        lma_obj = np.full(len(lma), -1, dtype=np.int64)
    m_ns = pd.DatetimeIndex(minutes).asi8
    prev_label, prev_minute, next_id, rows, members = {}, None, 0, [], []
    for m in m_ns:
        end = m + MIN
        a, b = np.searchsorted(gns, end - C.WINDOW_MIN * MIN), np.searchsorted(gns, end)
        if prev_minute is None or m - prev_minute != MIN:
            prev_label = {}
        prev_minute = m
        if b == a:
            prev_label = {}
            continue
        idx = np.arange(a, b)
        tree = cKDTree(gxy[idx])
        pairs = tree.query_pairs(C.LINK_KM, output_type='ndarray')
        n = len(idx)
        if len(pairs):
            adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            _, comp = connected_components(adj, directed=False)
        else:
            comp = np.arange(n)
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
        for c in range(comp.max() + 1):
            if c not in cid:
                cid[c] = next_id; next_id += 1
        labels = np.array([cid[c] for c in comp])
        prev_label = dict(zip(idx, labels))
        members.append((np.full(len(idx), m, dtype=np.int64), labels.astype(np.int64), idx.astype(np.int64)))
        if lma is not None:
            la, lb = np.searchsorted(lns, m), np.searchsorted(lns, end)
            if lb > la:
                d, j = tree.query(lxy[la:lb], distance_upper_bound=C.ASSIGN_KM)
                hit = np.isfinite(d)
                lma_obj[la:lb][hit] = labels[j[hit]]
                lma_obj[la:lb][~hit] = -2              # covered minute, no object nearby -> background
        cur = gns[idx] >= m
        last2 = gns[idx] >= m - MIN
        sub = glm.iloc[idx]
        df = pd.DataFrame({'obj': labels, 'cur': cur & in100[idx], 'last2': last2 & in100[idx], 'in100': in100[idx],
                           'area': sub.flash_area_km2.to_numpy(), 'ngroups': sub.n_groups_flash.to_numpy(),
                           'energy': sub.flash_energy.to_numpy(), 'dur': sub.duration_s.to_numpy(),
                           'x': gxy[idx, 0], 'y': gxy[idx, 1], 'dist': sub.distance_km.to_numpy(),
                           'small': (sub.flash_area_km2 < C.SMALL_FLASH_KM2).to_numpy(),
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
    if lma is not None:
        lma['obj'] = lma_obj
        lm = lma[lma.obj >= 0].assign(time_ns=lambda d: d.time.astype('int64') // MIN * MIN)
        O = O.merge(lm.groupby(['time_ns', 'obj']).size().rename('lma'), left_on=['time_ns', 'obj'], right_index=True, how='left')
        O['lma'] = O.lma.fillna(0)
    else:
        O['lma'] = np.nan
    M = pd.DataFrame({k: np.concatenate([t[i] for t in members]) for i, k in enumerate(('time_ns', 'obj', 'flash'))})
    return glm, lma, O, M


def object_history(O, T):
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
    meta = T.set_index(T.time.astype('int64'))[['cv_group', 'abi_age_min']]
    return O.join(meta, on='time_ns')


# ============================================================================ GLM pixel (L2 event) features
def l2_features(glm, M, hours):
    detail, pix = G.load_l2_detail(hours)
    key = glm[['file_start', 'flash_id']].reset_index(drop=True).assign(flash=np.arange(len(glm)))
    d = key.merge(detail, on=['file_start', 'flash_id'], how='left')
    fpix = key.merge(pix, on=['file_start', 'flash_id'], how='inner')[['flash', 'pix']]
    gns = glm.time.astype('int64').to_numpy(); area = glm.flash_area_km2.to_numpy()
    M = M.copy()
    M['age'] = (M.time_ns + MIN - gns[M.flash.to_numpy()]) / MIN
    flash_cols = {c: d[c].to_numpy() for c in ('n_events', 'n_pix', 'toe')}

    def block(sub, tag):
        f = sub.flash.to_numpy()
        t = sub.assign(area=area[f], **{c: v[f] for c, v in flash_cols.items()})
        g = t.groupby(['time_ns', 'obj'])
        out = pd.DataFrame({f'n_{tag}': g.size(), f'minfa_{tag}': g.area.min(), f'p10fa_{tag}': g.area.quantile(0.1),
                            f'toe_{tag}': g.toe.sum(min_count=1), f'events_pf_{tag}': g.n_events.mean(),
                            f'pix_pf_{tag}': g.n_pix.mean()})
        out[f'toe_pf_{tag}'] = out[f'toe_{tag}'] * 1e15 / out[f'n_{tag}']   # fJ per flash
        q = sub[['time_ns', 'obj', 'flash']].merge(fpix, on='flash')
        c = q.groupby(['time_ns', 'obj', 'pix']).size()
        h = c.groupby(level=[0, 1])
        out[f'fed_max_{tag}'] = h.max()
        out[f'fed_pix_{tag}'] = h.size()
        out[f'fed_pix3_{tag}'] = (c >= 3).groupby(level=[0, 1]).sum()
        return out

    a5 = block(M[M.age <= 5], '5m')
    a2 = block(M[M.age <= 2], '2m')[['n_2m', 'fed_max_2m', 'minfa_2m', 'toe_2m']]
    p5 = block(M[(M.age > 5) & (M.age <= 10)], 'p5')[['fed_max_p5', 'minfa_p5', 'toe_p5', 'n_p5']]
    F = a5.join(a2, how='outer').join(p5, how='outer')
    for c in ['n_5m', 'n_2m', 'n_p5', 'fed_max_5m', 'fed_max_2m', 'fed_max_p5', 'fed_pix_5m', 'fed_pix3_5m']:
        F[c] = F[c].fillna(0)
    F['d_fed_max'] = F.fed_max_5m - F.fed_max_p5
    F['d_minfa'] = np.log(F.minfa_5m) - np.log(F.minfa_p5)
    F['d_toe'] = np.log1p(F.toe_5m.fillna(0) * 1e15) - np.log1p(F.toe_p5.fillna(0) * 1e15)
    F['log_toe_5m'] = np.log1p(F.toe_5m.fillna(0) * 1e15)
    F = F.drop(columns=['toe_5m', 'toe_p5', 'toe_2m']).reset_index()
    inside = pd.to_datetime(F.time_ns, utc=True).dt.floor('h').isin(hours).to_numpy()
    l2cols = [c for c in F.columns if c not in ('time_ns', 'obj', 'n_5m', 'n_2m', 'n_p5')]
    F.loc[~inside, l2cols] = np.nan
    return F


# ============================================================================ extra ABI bands
def _scan_pos(st, t_ns):
    pos = np.searchsorted(st, t_ns, side='right') - 1
    age = (t_ns - st[np.clip(pos, 0, None)]) / MIN
    return np.clip(pos, 0, None), (pos >= 0) & (age <= C.MAX_ABI_AGE_MIN)


def _extra(ex):
    keep = ex['have']
    return ex['times'][keep], {k: ex[k][keep].astype(float) for k in ex if k not in ('times', 'have')}


def abi_regional(T, ex):
    st, f = _extra(ex)
    s = lambda k: f[k].reshape(len(st), -1)
    cold = s('n_cold').sum(1)
    mw = s('max_wvir')
    sc = pd.DataFrame({'log_ot2_px': np.log1p(s('n_wvirm2').sum(1)),
                       'max_wvir': np.fmax.reduce(np.where(np.isnan(mw), -np.inf, mw), axis=1)})
    sc.loc[~np.isfinite(sc.max_wvir), 'max_wvir'] = np.nan
    for k in ('d0713', 'd1315'):
        sc[k] = np.where(cold >= MIN_COLD, s('sum_' + k).sum(1) / np.maximum(cold, 1), np.nan)
    p, ok = _scan_pos(st, T.time.astype('int64').to_numpy() + MIN)
    out = sc[['log_ot2_px', 'max_wvir', 'd0713', 'd1315']].iloc[p].reset_index(drop=True).add_prefix('x_')
    out[~ok] = np.nan
    out.index = T.index
    return out


def abi_footprint(O, ex):
    st, f = _extra(ex)
    centers = -C.RADIUS_KM + (np.arange(C.NB) + 0.5) * C.BASE_CELL_KM
    CY, CX = np.meshgrid(centers, centers, indexing='ij')
    p, ok = _scan_pos(st, O.time_ns.to_numpy() + MIN)
    rad = np.clip(O.spread_km.to_numpy() * 1.5, 10, 40); cx, cy = O.cx.to_numpy(), O.cy.to_numpy()
    out = np.full((len(O), len(FPX)), np.nan)
    mw = np.where(np.isnan(f['max_wvir']), -np.inf, f['max_wvir'])
    for i in np.flatnonzero(ok):
        fp = (CX - cx[i]) ** 2 + (CY - cy[i]) ** 2 <= rad[i] ** 2
        if not fp.any():
            continue
        k = p[i]
        if f['n_px'][k][fp].sum() == 0:
            continue
        cold = f['n_cold'][k][fp].sum()
        mx = mw[k][fp].max()
        out[i, 0] = mx if np.isfinite(mx) else np.nan
        out[i, 1] = np.log1p(f['n_wvirm2'][k][fp].sum())
        if cold >= MIN_COLD:
            out[i, 2] = f['n_wvirm2'][k][fp].sum() / cold
            out[i, 3] = f['sum_d0713'][k][fp].sum() / cold
            out[i, 4] = f['sum_d1114'][k][fp].sum() / cold
            out[i, 5] = f['sum_d1315'][k][fp].sum() / cold
        out[i, 6] = np.nanmin(f['min_c08'][k][fp]) if np.isfinite(f['min_c08'][k][fp]).any() else np.nan
        if k > 0 and 9 <= (st[k] - st[k - 1]) / MIN <= 20:
            mp = mw[k - 1][fp].max()
            if np.isfinite(mp) and np.isfinite(out[i, 0]):
                out[i, 7] = out[i, 0] - mp
    return pd.DataFrame(out, columns=FPX, index=O.index)


# ============================================================================ everything
def build(days, use_lma=True, unreliable=None):
    """days: UTC dates. use_lma: read LMA archives (truth + station counts); False for prediction-only tables.
    unreliable: DataFrame of LMA periods to drop (status 'unreliable'), or None."""
    from . import abi as A
    t0 = time.time()
    days = [pd.Timestamp(d).normalize() for d in days]
    glm = G.clean_flashes(days)
    print(f'GLM flashes (<= {C.GLM_CLEAN_KM:.0f} km): {len(glm):,}', flush=True)
    lma = stations = None
    if use_lma:
        lma, stations, missing = L.load(days)
        if missing:
            print(f'  no LMA archive for {len(missing)} day(s): {[f"{d:%Y-%m-%d}" for d in missing]}; those days are dropped',
                  flush=True)
            days = [d for d in days if d not in missing]
        print(f'LMA flashes (>= {C.LMA_MIN_POINTS} sources, <= {C.RADIUS_KM:.0f} km): {len(lma):,}', flush=True)
    c13, ex = A.load_caches()
    print(f'ABI scans: {len(c13["times"]):,} (extra bands for {int(ex["have"].sum()):,})', flush=True)
    minutes = coverage_minutes(glm, days, unreliable if use_lma else None)
    T = minute_table(minutes, glm, lma, c13)
    glm_o, lma_o, O, M = build_objects(T.time, glm, lma)
    O = object_history(O, T)
    hours = G.downloaded_hours()
    O = O.merge(l2_features(glm_o, M, hours), on=['time_ns', 'obj'], how='left')
    tns = T.time.astype('int64').to_numpy(); row_of = pd.Series(np.arange(len(T)), index=tns)
    O = O[O.time_ns.isin(tns)].reset_index(drop=True); O['trow'] = row_of.reindex(O.time_ns).to_numpy()
    if lma_o is not None:
        bg = (lma_o[lma_o.obj == -2].time.astype('int64') // MIN * MIN).value_counts()
        T['lma_bg'] = bg.reindex(tns).fillna(0).to_numpy()
    else:
        T['lma_bg'] = np.nan
    for c in ['glm_1m', 'glm_2m', 'glm_10m', 'glm_10m_all', 'glm_10m_lag10', 'glm_10m_lag20', 'peak_1m_sofar',
              'glm_total_sofar', 'fed_max_5m', 'fed_pix_5m', 'fed_pix3_5m', 'fed_max_2m', 'minfa_5m', 'p10fa_5m', 'minfa_2m',
              'events_pf_5m', 'pix_pf_5m', 'toe_pf_5m']:
        O['log_' + c] = np.log1p(O[c])
    O['log_energy_pf'] = np.log(O.energy_pf)
    O = O.join(abi_footprint(O, ex)); T = T.join(abi_regional(T, ex))
    for c in REGX:
        O[c] = T[c].to_numpy()[O.trow]
    net = L.network_per_minute(T.time, stations)
    for c in net.columns:
        T[c] = net[c].to_numpy(); O[c] = T[c].to_numpy()[O.trow]
    print(f'tables built in {time.time() - t0:.0f} s: {len(T):,} minutes, {len(O):,} object-minutes, '
          f'{T.cv_group.nunique()} storm groups', flush=True)
    return T, O

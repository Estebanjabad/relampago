"""Shared data, CV and evaluation code for the RELAMPAGO GLM+ABI -> LMA regional flash-rate models.

Everything works on a 1-minute regional table (one row per covered UTC minute):
    table = build_minute_table()
Models predict LMA flashes per minute; evaluate() sums predictions to 10-min blocks and to the 15-min
windows centred on ABI scans (the NUEVO windows) and computes the fixed metric set.

Inputs: data_clean/ (from RELAMPAGO_data_cleaning.ipynb) and the 5-km ABI cache results_gridded/abi_cell_cache.npz.
All features are causal: they use only data up to the end of the minute.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CLEAN = ROOT / 'data_clean'
ABI_CACHE = Path(os.environ.get('RELAMPAGO_ABI_CACHE', ROOT / 'results_gridded' / 'abi_cell_cache.npz'))

CENTER_LAT, CENTER_LON, RADIUS_KM = -31.7, -64.1, 100.0
# Dec-Apr (Nov 2018 dropped 2026-11-23: LMA still being installed, <=7 stations; Lang 2020, 2023). RELAMPAGO_STUDY_START=2018-11-10
# would include November.
STUDY_START = pd.Timestamp(os.environ.get('RELAMPAGO_STUDY_START', '2018-12-01'), tz='UTC')
LMA_FIRST_RECORD = pd.Timestamp('2018-11-10 19:32', tz='UTC')   # first LMA flash; earlier minutes have no truth
STUDY_END = pd.Timestamp('2019-05-01', tz='UTC')
MIN_GLM_FLASHES_PER_DAY = 10
DAY_START_UTC_HOUR = 15          # convective day runs 15 UTC -> 15 UTC (local noon)
EVENT_GAP_MIN = 45
MAX_ABI_AGE_MIN = 20             # minutes after a scan time for which its features are used
BASE_CELL_KM, NB = 5.0, 40       # ABI cache grid (40 x 40 cells of 5 km)
KM_PER_DEG = 6371.0 * np.pi / 180
SMALL_FLASH_KM2 = 150.0


# ----------------------------------------------------------------------------------------------- data
def load_flashes():
    glm = pd.read_parquet(CLEAN / 'glm_clean.parquet')
    lma = pd.read_parquet(CLEAN / 'lma_clean.parquet')
    glm = glm[glm.distance_km <= RADIUS_KM].sort_values('time').reset_index(drop=True)
    lma = lma[lma.distance_km <= RADIUS_KM].sort_values('time').reset_index(drop=True)
    return glm, lma


def coverage_minutes(glm):
    """Covered UTC minutes: days with >= MIN_GLM_FLASHES_PER_DAY GLM flashes, Dec-Apr, minus LMA outages and LMA station dropouts (default since 2026-11-24;
    set RELAMPAGO_UNRELIABLE=data_clean/lma_unreliable_periods.csv for the old minutes)."""
    per_day = glm.time.dt.floor('D').value_counts()
    days = per_day[per_day >= MIN_GLM_FLASHES_PER_DAY].index
    days = days[(days >= STUDY_START) & (days < STUDY_END)].sort_values()
    minutes = pd.DatetimeIndex(np.concatenate([pd.date_range(d, d + pd.Timedelta(days=1), freq='1min',
                                                             inclusive='left').values for d in days]), tz='UTC')
    bad = pd.read_csv(os.environ.get('RELAMPAGO_UNRELIABLE', CLEAN / 'lma_unreliable_periods_dropouts.csv'), parse_dates=['start', 'end'])
    bad = bad[bad.status == 'unreliable']
    keep = np.ones(len(minutes), bool)
    for _, p in bad.iterrows():   # drop every minute that overlaps an outage
        keep &= ~((minutes < p.end) & (minutes + pd.Timedelta(minutes=1) > p.start))
    keep &= minutes >= LMA_FIRST_RECORD
    return minutes[keep]


def _xy_cell(lat, lon):
    dy = (np.asarray(lat) - CENTER_LAT) * KM_PER_DEG
    dx = (np.asarray(lon) - CENTER_LON) * KM_PER_DEG * np.cos(np.radians(CENTER_LAT))
    iy = np.clip(((dy + RADIUS_KM) // BASE_CELL_KM).astype(int), 0, NB - 1)
    ix = np.clip(((dx + RADIUS_KM) // BASE_CELL_KM).astype(int), 0, NB - 1)
    return iy, ix


def solar_zenith_deg(times):
    """Solar zenith angle at the LMA centre (NOAA approximation, ~0.5 deg)."""
    t = pd.DatetimeIndex(times)
    doy = t.dayofyear.to_numpy(); hour = (t.hour + t.minute / 60).to_numpy()
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    tst = hour * 60 + eqt + 4 * CENTER_LON
    ha = np.radians(tst / 4 - 180)
    lat = np.radians(CENTER_LAT)
    cosz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arccos(np.clip(cosz, -1, 1)))


# ----------------------------------------------------------------------------------------- the table
def build_minute_table():
    glm, lma = load_flashes()
    minutes = coverage_minutes(glm)
    m_ns = minutes.asi8
    T = pd.DataFrame({'time': minutes})

    def minute_index(times):
        ns = times.astype('int64').to_numpy()
        fl = ns - ns % 60_000_000_000
        pos = np.searchsorted(m_ns, fl)
        ok = (pos < len(m_ns)) & (m_ns[np.clip(pos, 0, len(m_ns) - 1)] == fl)
        return np.where(ok, pos, -1)

    n = len(T)
    li = minute_index(lma.time)
    T['lma'] = np.bincount(li[li >= 0], minlength=n)
    gi = minute_index(glm.time)
    g = glm[gi >= 0].assign(m=gi[gi >= 0])
    T['glm'] = np.bincount(g.m, minlength=n)
    agg = g.groupby('m').agg(groups=('n_groups_flash', 'sum'), area_sum=('flash_area_km2', 'sum'),
                             log_area_sum=('flash_area_km2', lambda a: np.log(a).sum()),
                             small=('flash_area_km2', lambda a: (a < SMALL_FLASH_KM2).sum()),
                             energy=('flash_energy', 'sum'), dist_sum=('distance_km', 'sum'),
                             dur_sum=('duration_s', 'sum'))
    for c in agg.columns:
        T[c] = 0.0
        T.loc[agg.index, c] = agg[c].to_numpy()
    # spatial structure of GLM within the minute (10-km cells)
    iy, ix = _xy_cell(g.flash_lat, g.flash_lon)
    cell10 = (iy // 2) * (NB // 2) + ix // 2
    cc = pd.DataFrame({'m': g.m.to_numpy(), 'c': cell10}).value_counts().rename('k').reset_index()
    T['glm_cells'] = 0.0; T['glm_max_cell'] = 0.0
    T.loc[cc.groupby('m').size().index, 'glm_cells'] = cc.groupby('m').size().to_numpy()
    T.loc[cc.groupby('m').k.max().index, 'glm_max_cell'] = cc.groupby('m').k.max().to_numpy()

    # contiguous segments of minutes (history features never cross a gap)
    gap = np.r_[True, np.diff(m_ns) != 60_000_000_000]
    T['segment'] = np.cumsum(gap)
    T = _history_features(T)
    T = T.join(_abi_features(T, glm))
    T['solar_zenith'] = solar_zenith_deg(T.time)
    T['glm_mean_dist'] = _ratio(_roll(T, 'dist_sum', 10), _roll(T, 'glm', 10))
    T = _groups(T)
    return T


def _ratio(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def _roll(T, col, w):
    """Trailing sum over the last w minutes (including the current), within a segment; NaN-safe start."""
    return T.groupby('segment')[col].transform(lambda s: s.rolling(w, min_periods=1).sum()).to_numpy()


def _history_features(T):
    for w in (2, 5, 10, 30):
        T[f'glm_{w}m'] = _roll(T, 'glm', w)
    for w in (5, 10):
        T[f'groups_{w}m'] = _roll(T, 'groups', w)
    T['glm_prev10m'] = T.groupby('segment').glm.transform(lambda s: s.shift(10).rolling(10, min_periods=1).sum()).fillna(0).to_numpy()
    T['glm_trend10'] = np.log1p(T.glm_10m) - np.log1p(T.glm_prev10m)
    T['glm_mean_area_10m'] = _ratio(_roll(T, 'area_sum', 10), T.glm_10m)
    T['glm_geo_area_10m'] = np.exp(_ratio(_roll(T, 'log_area_sum', 10), T.glm_10m))
    T['glm_small_frac_10m'] = _ratio(_roll(T, 'small', 10), T.glm_10m)
    T['glm_groups_per_flash_10m'] = _ratio(T.groups_10m, T.glm_10m)
    T['glm_energy_per_flash_10m'] = _ratio(_roll(T, 'energy', 10), T.glm_10m)
    T['glm_dur_per_flash_10m'] = _ratio(_roll(T, 'dur_sum', 10), T.glm_10m)
    T['glm_cells_10m_max'] = T.groupby('segment').glm_cells.transform(lambda s: s.rolling(10, min_periods=1).max()).to_numpy()
    T['glm_max_cell_10m'] = T.groupby('segment').glm_max_cell.transform(lambda s: s.rolling(10, min_periods=1).max()).to_numpy()
    T['glm_conc_10m'] = _ratio(T.glm_max_cell_10m, T.glm_10m)   # share of flashes in the busiest cell-minute
    T['glm_peak_30m'] = T.groupby('segment').glm.transform(lambda s: s.rolling(30, min_periods=1).max()).to_numpy()
    return T


def _abi_features(T, glm):
    """Features of the latest ABI scan at or before each minute (5-km cache), plus scan age and cooling."""
    z = np.load(ABI_CACHE, allow_pickle=False)
    st = z['times']; nv = z['n_valid'].astype(float)
    valid = nv.sum(axis=(1, 2)) > 0
    st = st[valid]
    f = {k: z[k][valid] for k in ['min_tb', 'sum_tb', 'n_valid', 'n_le_40', 'n_le_50', 'n_le_60']}
    nvs = f['n_valid'].sum(axis=(1, 2)).astype(float)
    scan = pd.DataFrame({'scan_ns': st})
    scan['abi_min_tb'] = np.fmin.reduce(f['min_tb'].reshape(len(st), -1), axis=1)
    for c in (40, 50, 60):
        scan[f'abi_cold{c}_frac'] = f[f'n_le_{c}'].sum(axis=(1, 2)) / nvs
    scan['abi_mean_tb'] = f['sum_tb'].sum(axis=(1, 2)) / nvs
    # number of 5-km cells colder than -60 at their minimum (core count) and 10th percentile of cell minima
    mins = f['min_tb'].reshape(len(st), -1)
    scan['abi_cells_min_le_60'] = (mins <= -60).sum(axis=1)
    scan['abi_cells_min_le_70'] = (mins <= -70).sum(axis=1)
    # cooling relative to the previous scan when it is 10-20 min earlier
    dt = np.diff(st, prepend=st[0] - 10**15) / 6e10
    ok = (dt >= 9) & (dt <= 20)
    for c in ['abi_min_tb', 'abi_cold50_frac', 'abi_cold60_frac', 'abi_cells_min_le_60']:
        d = scan[c].diff().to_numpy(); d[~ok] = np.nan
        scan[f'd_{c}'] = d
    # GLM-weighted cloud-top: mean of cell minimum Tb over cells with GLM flashes in the 10 min before the scan
    gns = glm.time.astype('int64').to_numpy()
    iy, ix = _xy_cell(glm.flash_lat, glm.flash_lon)
    core = np.full(len(st), np.nan); core_cold = np.full(len(st), np.nan)
    for i, t in enumerate(st):
        a, b = np.searchsorted(gns, t - 600_000_000_000), np.searchsorted(gns, t)
        if b > a:
            v = f['min_tb'][i][iy[a:b], ix[a:b]]
            core[i] = np.nanmean(v)
            core_cold[i] = np.nanmin(v)
    scan['abi_tb_at_glm'] = core
    scan['abi_min_tb_at_glm'] = core_cold
    # map each minute (its end) to the latest scan
    m_end = T.time.astype('int64').to_numpy() + 60_000_000_000
    pos = np.searchsorted(st, m_end, side='right') - 1
    age = (m_end - st[np.clip(pos, 0, None)]) / 6e10
    use = (pos >= 0) & (age <= MAX_ABI_AGE_MIN)
    out = scan.drop(columns='scan_ns').iloc[np.clip(pos, 0, None)].reset_index(drop=True)
    out[~use] = np.nan
    out['abi_age_min'] = np.where(use, age, np.nan)
    out.index = T.index
    return out


def _groups(T):
    """Satellite events and CV storm groups (convective days joined when an event crosses 15 UTC)."""
    T['convective_day'] = (T.time - pd.Timedelta(hours=DAY_START_UTC_HOUR)).dt.strftime('%Y-%m-%d')
    T['active'] = (T.glm_10m > 0) | (T.abi_min_tb <= -40)
    act = T.loc[T.active, ['time', 'convective_day']]
    eid = (act.time.diff().dt.total_seconds().div(60) > EVENT_GAP_MIN).cumsum()
    T['event_id'] = pd.Series(pd.NA, index=T.index, dtype='Int64')
    T.loc[act.index, 'event_id'] = eid.astype('Int64')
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


# ---------------------------------------------------------------------------------------- CV + metrics
def logo_splits(T):
    """Leave-one-storm-group-out. Minutes of other groups within 60 min of the held-out group are dropped."""
    ns = T.time.astype('int64').to_numpy()
    for g in sorted(T.cv_group.unique()):
        va = np.flatnonzero(T.cv_group.to_numpy() == g)
        lo, hi = ns[va].min() - 3_600_000_000_000, ns[va].max() + 3_600_000_000_000
        tr = np.flatnonzero((T.cv_group.to_numpy() != g) & ((ns < lo) | (ns > hi)))
        yield g, tr, va


def block_sums(T, values, minutes=10):
    """Sum per-minute values into fixed UTC blocks (only complete blocks, i.e. all minutes covered)."""
    key = T.time.dt.floor(f'{minutes}min')
    d = pd.DataFrame({'k': key, 'v': np.asarray(values, float), 'g': T.cv_group.to_numpy()})
    s = d.groupby('k').agg(v=('v', 'sum'), n=('v', 'size'), g=('g', 'first'))
    return s[s.n == minutes]


def scan_windows(T, values):
    """Sum per-minute values over the 15-min windows centred on ABI scan times (NUEVO's windows, +-7 min)."""
    z = np.load(ABI_CACHE, allow_pickle=False)
    st = pd.to_datetime(z['times'], utc=True).floor('1min')
    pos = pd.Series(np.arange(len(T)), index=T.time)
    v = np.asarray(values, float); rows = []
    for t in st:
        idx = pos.reindex(pd.date_range(t - pd.Timedelta(minutes=7), t + pd.Timedelta(minutes=7), freq='1min')).to_numpy()
        if np.isnan(idx).any():
            continue
        idx = idx.astype(int)
        rows.append((t, v[idx].sum(), T.cv_group.iloc[idx[7]]))
    return pd.DataFrame(rows, columns=['time', 'v', 'g']).set_index('time')


BIG_GROUP = '2019-01-25'


def evaluate(T, pred, label=''):
    """Fixed metric set. pred: LMA flashes per minute, aligned with T."""
    y10, p10 = block_sums(T, T.lma, 10), block_sums(T, pred, 10)
    y, p, g = y10.v.to_numpy(), p10.v.to_numpy(), y10.g.to_numpy()
    act = y >= 100                                     # >= 10 LMA flashes / min on average
    out = {'model': label}
    out['logRMSE_10min_active'] = np.sqrt(np.mean((np.log1p(p[act]) - np.log1p(y[act])) ** 2))
    gs = pd.DataFrame({'y': y, 'p': p, 'g': g}).groupby('g').sum()
    gs = gs[gs.y >= 5000]
    out['storm_total_abs_log_ratio_median'] = float(np.median(np.abs(np.log(gs.p / gs.y))))
    out['storm_total_ratio_IQR'] = f'{np.percentile(gs.p / gs.y, 25):.2f}-{np.percentile(gs.p / gs.y, 75):.2f}'
    # rise tracking on 10-min blocks: change vs the previous block where both are complete and consecutive
    d = pd.DataFrame({'y': y, 'p': p}, index=y10.index)
    prev = d.shift(1); consecutive = (d.index.to_series().diff() == pd.Timedelta(minutes=10)).to_numpy()
    dy, dp = (d.y - prev.y).to_numpy(), (d.p - prev.p).to_numpy()
    big = consecutive & (np.maximum(d.y, prev.y).to_numpy() >= 200)   # >= 20 flashes/min in one of the two
    out['rise_corr_big'] = np.corrcoef(dy[big], dp[big])[0, 1]
    rises = big & (dy >= 100)
    out['rise_captured_median'] = float(np.median(dp[rises] / dy[rises]))
    out['n_rises'] = int(rises.sum())
    w = scan_windows(T, T.lma); wp = scan_windows(T, pred)
    e = wp.v.to_numpy() - w.v.to_numpy(); nb = w.g.to_numpy() != BIG_GROUP
    out['RMSE_15min'] = np.sqrt(np.mean(e ** 2))
    out['RMSE_15min_no_0125'] = np.sqrt(np.mean(e[nb] ** 2))
    yy = w.v.to_numpy(); out['R2_15min'] = 1 - np.sum(e ** 2) / np.sum((yy - yy.mean()) ** 2)
    out['sum_ratio'] = float(np.sum(pred) / T.lma.sum())
    return out


def storm_bootstrap(T, pred_a, pred_b, metric='logRMSE_10min_active', n_boot=1000, seed=0):
    """Bootstrap over storm groups of metric(b) - metric(a) on 10-min blocks. Negative = b better (for errors)."""
    y10, a10, b10 = block_sums(T, T.lma), block_sums(T, pred_a), block_sums(T, pred_b)
    y, a, b, g = y10.v.to_numpy(), a10.v.to_numpy(), b10.v.to_numpy(), y10.g.to_numpy()
    groups = np.unique(g); idx = {k: np.flatnonzero(g == k) for k in groups}
    rng = np.random.default_rng(seed); diffs = []

    def lr(p, yv):
        m = yv >= 100
        return np.sqrt(np.mean((np.log1p(p[m]) - np.log1p(yv[m])) ** 2)) if m.any() else np.nan
    for _ in range(n_boot):
        ii = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        diffs.append(lr(b[ii], y[ii]) - lr(a[ii], y[ii]))
    diffs = np.array(diffs)
    return float(np.nanmean(diffs)), np.nanpercentile(diffs, [2.5, 97.5]), float(np.nanmean(diffs < 0))

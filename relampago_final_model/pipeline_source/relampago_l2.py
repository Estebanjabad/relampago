"""GLM L2 detail (events / groups) per storm object: the quantities of NOAA's GLM gridded products, computed per
object-minute from the official L2 LCFA files downloaded to glm_l2/hours/.

Per flash (joined to data_clean/glm_clean.parquet on file_start + flash_id):
  n_events, n_pix (distinct GLM pixels lit), toe (total optical energy, sum of event energy), max_event_energy
Per object-minute, from the object's member flashes in the last 2 / 5 minutes (causal), and the 5 minutes before:
  fed_max_5m      flash extent density peak: most distinct flashes touching one GLM pixel
  fed_pix_5m      pixels touched by >= 1 flash (lit footprint);  fed_pix3_5m: pixels with >= 3 flashes
  minfa_5m / p10fa_5m   minimum / 10th-percentile flash area (km2)
  toe_5m, toe_pf_5m     total optical energy and its mean per flash
  events_pf_5m, pix_pf_5m
  d_fed_max, d_minfa, d_toe   change vs the previous 5 minutes (5-10 min ago)
  glm_5m_obj, accel_2v5       short-window rate and acceleration (object GLM rate last 2 min vs last 5 min)
A pixel is identified by its event centroid rounded to 0.001 deg (GLM events report the pixel centroid).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HOURS = ROOT / 'glm_l2' / 'hours'
MIN = 60_000_000_000


def load_l2_flash_detail():
    """Per-flash L2 stats and a (flash key, pixel) table for all downloaded hours."""
    fl, px = [], []
    for p in sorted(HOURS.glob('*_files.parquet')):
        tag = p.name[:10]
        f = pd.read_parquet(HOURS / f'{tag}_flashes.parquet')
        if not len(f) or 'flash_id' not in f:
            continue
        g = pd.read_parquet(HOURS / f'{tag}_groups.parquet', columns=['file_start', 'group_id', 'flash_id'])
        e = pd.read_parquet(HOURS / f'{tag}_events.parquet', columns=['file_start', 'group_id', 'lat', 'lon', 'energy_J'])
        e = e.merge(g, on=['file_start', 'group_id'], how='inner')
        e['pix'] = (np.round(e.lat * 1000).astype(np.int64) * 1_000_000 + np.round(e.lon * 1000).astype(np.int64))
        s = e.groupby(['file_start', 'flash_id']).agg(n_events=('energy_J', 'size'), n_pix=('pix', 'nunique'),
                                                      toe=('energy_J', 'sum'), max_event_energy=('energy_J', 'max'))
        fl.append(s.reset_index())
        px.append(e[['file_start', 'flash_id', 'pix']].drop_duplicates())
    return pd.concat(fl, ignore_index=True), pd.concat(px, ignore_index=True)


def object_l2_features(glm, M, covered_hours=None):
    """glm: flash table returned by relampago_objects.build_objects; M: its member table (time_ns, obj, flash).
    covered_hours: set of UTC hour timestamps that have L2 files; object-minutes outside get NaN features."""
    detail, pix = load_l2_flash_detail()
    key = glm[['file_start', 'flash_id']].reset_index(drop=True).assign(flash=np.arange(len(glm)))
    d = key.merge(detail, on=['file_start', 'flash_id'], how='left')
    print(f'L2 match: {d.n_events.notna().mean():.4f} of GLM flashes have L2 detail')
    fidx = d.flash.to_numpy()
    fpix = key.merge(pix, on=['file_start', 'flash_id'], how='inner')[['flash', 'pix']]
    gns = glm.time.astype('int64').to_numpy()
    area = glm.flash_area_km2.to_numpy()
    M = M.copy()
    M['age'] = (M.time_ns + MIN - gns[M.flash.to_numpy()]) / MIN          # minutes since the flash, window end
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
        if c in F:
            F[c] = F[c].fillna(0)
    F['d_fed_max'] = F.fed_max_5m - F.fed_max_p5
    F['d_minfa'] = np.log(F.minfa_5m) - np.log(F.minfa_p5)
    F['d_toe'] = np.log1p(F.toe_5m.fillna(0) * 1e15) - np.log1p(F.toe_p5.fillna(0) * 1e15)
    F['glm_5m_obj'] = F.n_5m
    F['accel_2v5'] = F.n_2m / 2 - F.n_5m / 5
    F['log_toe_5m'] = np.log1p(F.toe_5m.fillna(0) * 1e15)
    F = F.drop(columns=['toe_5m', 'toe_p5', 'toe_2m'])
    F = F.reset_index()
    if covered_hours is not None:
        inside = pd.to_datetime(F.time_ns, utc=True).dt.floor('h').isin(covered_hours).to_numpy()
        l2cols = [c for c in F.columns if c not in ('time_ns', 'obj', 'glm_5m_obj', 'accel_2v5', 'n_5m', 'n_2m', 'n_p5')]
        F.loc[~inside, l2cols] = np.nan
    return F


L2_FEATURES = ['fed_max_5m', 'fed_pix_5m', 'fed_pix3_5m', 'minfa_5m', 'p10fa_5m', 'toe_pf_5m', 'events_pf_5m', 'pix_pf_5m',
               'fed_max_2m', 'minfa_2m', 'd_fed_max', 'd_minfa', 'd_toe', 'log_toe_5m']
SHORT_FEATURES = ['glm_5m_obj', 'accel_2v5']

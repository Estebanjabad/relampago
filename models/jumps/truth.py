"""Step 0: reference (truth) lightning jumps from LMA flashes alone.

LMA cells: models/jumps/track.py on LMA flash centroids, window 5 min, link 4 km (closest match in scale to the 6-km
GLM objects: largest-cell share 0.70 vs 0.68, rms spread 9.0 vs 9.6 km; explore_tracking.py).
Covered minutes = relampago_lib.coverage_minutes (paper-documented dropouts and LMA outages removed).
Outputs (models/cache/jumps/):
  lma_cells.parquet    one row per (cell, minute): n_1m, cx, cy, spread, merged, r2, dfrdt, sigma, hist_ok
  truth_jumps.parquet  one row per jump: definition, cell, time, cx, cy, r2, dfrdt, sigma, cv_group, station_change
  region_jumps.parquet same rule on the whole-domain LMA minute rate
Run: python -P models/jumps/truth.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import relampago_lib as R
from relampago_objects import _xy
from track import track
import jumps as J

WINDOW_MIN, LINK_KM = 5, 4.0
OUT = R.ROOT / 'models' / 'cache' / 'jumps'


def station_count_per_file():
    D = pd.read_parquet(R.ROOT / 'models' / 'cache' / 'lma_headers.parquet')
    return D.groupby('start').station.size()


def station_change(times, nfile):
    """True if the listed station count changed between the file of t-13 min and the file of t."""
    t = pd.DatetimeIndex(times)
    a = nfile.reindex(t.floor('10min')).to_numpy(float)
    b = nfile.reindex((t - pd.Timedelta(minutes=HIST_MIN)).floor('10min')).to_numpy(float)
    return np.isfinite(a) & np.isfinite(b) & (a != b)


HIST_MIN = J.HIST


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    glm, lma = R.load_flashes()
    minutes = R.coverage_minutes(glm)
    lx, ly = _xy(lma.ctr_lat, lma.ctr_lon)
    C, _ = track(lma.time.astype('int64').to_numpy(), np.asarray(lx), np.asarray(ly), minutes, WINDOW_MIN, LINK_KM)
    C = J.series_stats(C)
    C['merge_recent'] = C.merged | C.groupby('seg').merged.shift(1, fill_value=False)
    C.to_parquet(OUT / 'lma_cells.parquet')

    groups = pd.read_parquet(R.ROOT / 'models' / 'cache' / 'paper_link6' / 'minute_table.parquet',
                             columns=['time', 'cv_group']).set_index('time').cv_group
    nfile = station_count_per_file()
    rows = []
    for name, p in J.DEFS.items():
        cand = J.candidates(C, **p)
        idx = J.jumps_from_candidates(C, cand, exclude=C.merge_recent)
        n_merge = len(J.jumps_from_candidates(C, cand)) - len(idx)
        j = C.loc[idx, ['cell', 'time', 'time_ns', 'cx', 'cy', 'n_1m', 'r2', 'dfrdt', 'sigma']].assign(definition=name)
        print(f'{name}: {len(idx)} jumps ({n_merge} more were dropped as merge artefacts)')
        rows.append(j)
    T = pd.concat(rows, ignore_index=True)
    # sustained2: schultz2 jumps whose cell rate 6-15 min after the jump is >= 1.5x its mean rate over the 10 min before
    # (t-12..t-3). Minutes after the cell ends count as missing; no minute at all after -> not sustained.
    L = C.set_index(['cell', 'time_ns']).n_1m
    def mean_rate(c, t0, a, b):
        v = L.reindex(pd.MultiIndex.from_arrays([[c] * (b - a), t0 + np.arange(a, b) * J.MIN])).to_numpy(float)
        return np.nanmean(v) if np.isfinite(v).any() else np.nan
    T['before'] = [mean_rate(c, t, -12, -2) for c, t in zip(T.cell, T.time_ns)]
    T['after'] = [mean_rate(c, t, 6, 16) for c, t in zip(T.cell, T.time_ns)]
    lasting = []
    for src, dst in (('schultz2', 'sustained2'), ('chronis3', 'sustained3')):
        s = T[(T.definition == src) & (T.after >= 1.5 * T.before)].assign(definition=dst)
        print(f'{dst}: {len(s)} of {(T.definition == src).sum()} {src} jumps')
        lasting.append(s)
    T = pd.concat([T] + lasting, ignore_index=True)
    T['dist_km'] = np.hypot(T.cx, T.cy)
    T['cv_group'] = groups.reindex(T.time).to_numpy()
    T['station_change'] = station_change(T.time, nfile)
    T.to_parquet(OUT / 'truth_jumps.parquet')

    # regional (whole-domain) version
    reg = pd.DataFrame({'time': minutes})
    reg['time_ns'] = reg.time.astype('int64'); reg['cell'] = 0
    fl = (lma.time.astype('int64') // J.MIN * J.MIN).to_numpy()
    li = np.clip(np.searchsorted(reg.time_ns.to_numpy(), fl), 0, len(reg) - 1)
    li = li[reg.time_ns.to_numpy()[li] == fl]
    reg['n_1m'] = np.bincount(li, minlength=len(reg))
    reg = J.series_stats(reg)
    rr = []
    for name, p in J.DEFS.items():
        idx = J.jumps_from_candidates(reg, J.candidates(reg, **p))
        rr.append(reg.loc[idx, ['time', 'r2', 'dfrdt', 'sigma']].assign(definition=name))
        print(f'regional {name}: {len(idx)} jumps')
    RJ = pd.concat(rr, ignore_index=True)
    RJ['cv_group'] = groups.reindex(RJ.time).to_numpy()
    RJ['station_change'] = station_change(RJ.time, nfile)
    RJ.to_parquet(OUT / 'region_jumps.parquet')
    reg.to_parquet(OUT / 'region_lma.parquet')

    # summary
    for name in J.TRUTH_DEFS:
        t = T[T.definition == name]
        print(f'\n== {name}: {len(t)} cell jumps, {t.station_change.sum()} at a station-count change, '
              f'{t.cv_group.nunique()} storm groups')
        print('  R2 at jump (fl/min): median %.0f, IQR %.0f-%.0f' % tuple(t.r2.quantile([.5, .25, .75])))
        print('  distance from centre: median %.0f km' % t.dist_km.median())
        print('  per storm group:', t.cv_group.value_counts().to_dict())
    hours = C.groupby('time_ns').n_1m.sum()
    print(f'\nactive LMA hours (>=10 fl/min in domain): {(hours >= 10).sum() / 60:.0f}')


if __name__ == '__main__':
    main()

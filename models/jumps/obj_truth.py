"""Per-object reference jumps: the Schultz 2σ rule (>= 10/min) on each 6-km GLM object's TRUE LMA rate (the LMA flashes
assigned to the object, i.e. the flash-rate estimator's training target). Jumps at or right after an object merge are
dropped, as for the LMA cells.
  obj2   all such jumps
  obj2s  lasting: object LMA rate 6-15 min after >= 1.5x its mean over t-12..t-3 (as sustained2 in truth.py)
Appends (replaces) these rows in models/cache/jumps/truth_jumps.parquet.
Run: python -P models/jumps/obj_truth.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import jumps as J
import detect as D


def main():
    G = D.object_table()
    G = G.merge(pd.read_parquet(D.OBJ_PRED, columns=['time_ns', 'obj', 'lma']), on=['time_ns', 'obj'], how='left')
    assert G.lma.notna().all()
    S = D.prepare(G, 'lma')
    p = J.DEFS['schultz2']
    idx = J.jumps_from_candidates(S, J.candidates(S, **p), exclude=S.merge_recent)
    T = S.loc[idx, ['cell', 'time_ns', 'cx', 'cy', 'lma', 'r2', 'dfrdt', 'sigma', 'cv_group']].rename(columns={'lma': 'n_1m'})
    T['time'] = pd.to_datetime(T.time_ns, utc=True)
    L = S.set_index(['cell', 'time_ns']).lma
    def mean_rate(c, t0, a, b):
        v = L.reindex(pd.MultiIndex.from_arrays([[c] * (b - a), t0 + np.arange(a, b) * J.MIN])).to_numpy(float)
        return np.nanmean(v) if np.isfinite(v).any() else np.nan
    T['before'] = [mean_rate(c, t, -12, -2) for c, t in zip(T.cell, T.time_ns)]
    T['after'] = [mean_rate(c, t, 6, 16) for c, t in zip(T.cell, T.time_ns)]
    T['dist_km'] = np.hypot(T.cx, T.cy)
    T['station_change'] = False
    T = pd.concat([T.assign(definition='obj2'), T[T.after >= 1.5 * T.before].assign(definition='obj2s')], ignore_index=True)
    TJ = pd.read_parquet(D.CACHE / 'truth_jumps.parquet')
    TJ = TJ[~TJ.definition.isin(['obj2', 'obj2s'])]
    out = pd.concat([TJ, T[TJ.columns]], ignore_index=True)
    out.to_parquet(D.CACHE / 'truth_jumps.parquet')
    for d in ('obj2', 'obj2s'):
        t = T[T.definition == d]
        print(f'{d}: {len(t)} object jumps in {t.cv_group.nunique()} storm groups; R2 median {t.r2.median():.0f}/min; '
              f'per group {t.cv_group.value_counts().to_dict()}')
    # overlap with the LMA-cell truth (15 km, +-2 min)
    for d, c in (('obj2', 'schultz2'), ('obj2s', 'sustained2')):
        a, b = T[T.definition == d].reset_index(drop=True), TJ[TJ.definition == c].reset_index(drop=True)
        ma, mb, _ = D.match_alerts(a, b)
        print(f'{d} vs cell truth {c}: {ma.mean():.0%} of object jumps match a cell jump; {mb.mean():.0%} of cell jumps match')


if __name__ == '__main__':
    main()

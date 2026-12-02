"""Data for the storm viewer's Houston tab -> storm_viewer/site/sites.json.

From models/houston/transfer/{summary.json, preds_<site>.parquet} (flash-rate model, out-of-fold, strict LMA rule) and
models/houston/surge_sites/summary.json (surge / rise / nowcast). Storm episodes: runs of active 5-min bins (>= 1 LMA
flash/min) within a storm group, split at >= 2 h quiet, +-30 min padding, >= MIN_FLASHES strict LMA flashes. Per episode:
5-min means of LMA (truth), raw GLM and the four estimates (same site, pooled, other site only, GLM x ratio), gaps as null, and
the log error of each estimate on 10-min blocks with >= 10 LMA flashes/min (as metrics.evaluate).
Run: python -E -P models/houston/build_sites_view.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'storm_viewer' / 'site' / 'sites.json'
ARMS = ['within', 'pooled', 'transfer', 'glm_k_within']
MIN_FLASHES = 3000


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 3)
    if isinstance(x, np.integer):
        return int(x)
    return x


def storms(site):
    """storm episodes: active 5-min bins (>= 1 LMA flash/min) of a storm group, split where >= 2 h are quiet"""
    P = pd.read_parquet(HERE / 'transfer' / f'preds_{site}.parquet')
    P['time'] = pd.to_datetime(P.time, utc=True)
    out = []
    for g, d in P.groupby('cv_group'):
        d = d.set_index('time').sort_index()
        b = d[['lma', 'glm'] + ARMS].resample('5min').mean()            # per-minute mean of the covered minutes
        n = d.lma.resample('5min').size()
        b[n < 3] = np.nan                                         # mostly uncovered bins -> gap
        act = np.flatnonzero(b.lma.to_numpy() >= 1)
        if not len(act):
            continue
        cut = np.flatnonzero(np.diff(act) > 24) + 1               # > 2 h between active bins -> new episode
        for run in np.split(act, cut):
            lo, hi = max(0, run[0] - 6), min(len(b) - 1, run[-1] + 6)
            e = b.iloc[lo:hi + 1]
            k = d[(d.index >= e.index[0]) & (d.index < e.index[-1] + pd.Timedelta('5min'))]
            if k.lma.sum() < MIN_FLASHES:
                continue
            ka = k[k.has_abi]
            blk = ka[['lma'] + ARMS].resample('10min').agg(['sum', 'size'])
            ok = (blk[('lma', 'size')] == 10) & (blk[('lma', 'sum')] >= 100)
            err = {a: float(np.sqrt(np.mean((np.log1p(blk.loc[ok, (a, 'sum')]) - np.log1p(blk.loc[ok, ('lma', 'sum')])) ** 2)))
                   if ok.sum() >= 3 else None for a in ARMS}
            out.append(dict(g=str(g).split('_', 1)[1], t0=e.index[0].isoformat(), step=5, n_active_blocks=int(ok.sum()),
                            tot=dict(lma=float(k.lma.sum()), glm=float(k.glm.sum()), **{a: float(k[a].sum()) for a in ARMS}),
                            err=err, peak=float(e.lma.max()),
                            s={c: [None if not np.isfinite(v) else round(float(v), 1) for v in e[c].to_numpy()] for c in ['lma', 'glm'] + ARMS}))
    return sorted(out, key=lambda r: r['t0'])


def main():
    T = json.loads((HERE / 'transfer' / 'summary.json').read_text())
    S = json.loads((HERE / 'surge_sites' / 'summary.json').read_text())
    data = dict(built=pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC'),
                sites=T['sites'], rate=T['scores'], rate_diff=T['diff_vs_within'],
                surge_sites=S['sites'], surge=S['scores'], surge_diff=S['pooled_minus_within'],
                storms={s: storms(s) for s in ('houston', 'relampago')})
    OUT.write_text(json.dumps(clean(data), separators=(',', ':'), allow_nan=False))
    print(f'{OUT}: {OUT.stat().st_size / 1e6:.2f} MB; storms ' + ', '.join(f'{k} {len(v)}' for k, v in data['storms'].items()))


if __name__ == '__main__':
    main()

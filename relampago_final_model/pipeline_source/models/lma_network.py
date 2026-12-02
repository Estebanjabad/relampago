"""LMA network state per minute: number of working stations.

DEFAULT (since 2026-11-26): per_minute_header = stations LISTED in each 10-min LMA file header (models/phase0/
lma_headers.py -> models/cache/lma_headers.parquet). It is fixed before any flash is located, so it does not leak the
truth. Same accuracy as the inferred count below (simple5: 0.389 vs 0.383, n.s.; models/eval_net_source.py).
RELAMPAGO_NET_SOURCE=inferred gives the OLD inferred count described below (17a, iteration 20 and older used it). It
rises with LMA activity at a fixed number of listed stations (corr +0.28..+0.67), i.e. it partly measures the truth.

Old inferred count, from models/cache/lma_stations.parquet:

Only the station COUNT is used as a model input (not e.g. mean stations per source, which depends on where the storm's
sources are and would leak truth information). It is computed from all sources of the 10-min files (any range):
  net_nst_1h   highest station count seen on >= 1% of sources, sources pooled over the files within +-30 min
  net_nst_day  same, pooled over the whole UTC day
Files/hours with < 2000 pooled sources get the day value; days with < 2000 sources get NaN.
FULL_NETWORK is the value used for the 'full network' estimate (what a 10-station network would have counted).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
COLS = ['net_nst_1h', 'net_nst_day']
FULL_NETWORK = {'net_nst_1h': 10.0, 'net_nst_day': 10.0}


def _nst(H):
    tot = H.sum(1, keepdims=True)
    cum = np.divide(H[:, ::-1].cumsum(1)[:, ::-1], tot, out=np.zeros_like(H), where=tot > 0)
    return np.where(tot[:, 0] >= 2000, 6 + (cum >= 0.01).sum(1) - 1, np.nan).astype(float)


def per_file():
    S = pd.read_parquet(ROOT / 'models' / 'cache' / 'lma_stations.parquet').sort_values('start').reset_index(drop=True)
    S['start'] = pd.to_datetime(S.start, utc=True)
    H = S[[f'src_st{k}' for k in range(6, 12)]].to_numpy(float)
    day = S.day.to_numpy(); P = np.zeros_like(H)
    for i in range(len(S)):
        lo, hi = max(0, i - 3), min(len(S), i + 4)
        sel = np.arange(lo, hi)[day[lo:hi] == day[i]]
        P[i] = H[sel].sum(0)
    S['net_nst_1h'] = _nst(P)
    Dh = pd.DataFrame(H).groupby(day).transform('sum').to_numpy()
    S['net_nst_day'] = _nst(Dh)
    S['net_nst_1h'] = S.net_nst_1h.fillna(S.net_nst_day)
    return S[['start', 'day'] + COLS]


def per_minute_header(T):
    """Leak-free alternative (env RELAMPAGO_NET_SOURCE=header): stations LISTED in each 10-min file's lma_analysis header
    (models/phase0/lma_headers.py), which is fixed before any source is located and exists even for files without
    lightning. Same column names so every model picks it up: net_nst_1h = that file's listed count, net_nst_day = median
    listed count over the UTC day's files. Minutes without a file get the day value."""
    D = pd.read_parquet(ROOT / 'models' / 'cache' / 'lma_headers.parquet')
    F = D.groupby('start').station.size().rename('n').reset_index()
    F['day'] = F.start.dt.strftime('%Y%m%d')
    dayv = F.groupby('day').n.median()
    f = F.set_index('start').n.reindex(T.time.dt.floor('10min')).to_numpy(float)
    d = T.time.dt.strftime('%Y%m%d').map(dayv).to_numpy(float)
    return pd.DataFrame({'net_nst_1h': np.where(np.isfinite(f), f, d), 'net_nst_day': d}, index=T.index)


def per_minute(T):
    import os
    if os.environ.get('RELAMPAGO_NET_SOURCE', 'header') == 'header':     # default since 2026-11-26 (leak-free)
        return per_minute_header(T)
    S = per_file().set_index('start')
    out = S[COLS].reindex(T.time.dt.floor('10min')).reset_index(drop=True)
    # minutes whose 10-min file is missing: day value of that day
    dayv = S.groupby('day').net_nst_day.first()
    d = T.time.dt.strftime('%Y%m%d').map(dayv).to_numpy()
    for c in COLS:
        out[c] = out[c].fillna(pd.Series(d)).to_numpy()
    out.index = T.index
    return out

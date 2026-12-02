"""Cross-validation splits and scores, copied unchanged from the project library (pipeline_source/relampago_lib.py and
pipeline_source/models/eval_network.py). Only change: the ABI scan times come from data/abi_scan_times.parquet instead of
the ABI cache file."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BIG_GROUP = '2019-01-25'          # the storm that dominates the 15-min RMSE; also reported without it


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
    """Sum per-minute values over the 15-min windows centred on ABI scan times (+-7 min)."""
    st = pd.to_datetime(pd.read_parquet(HERE / 'data' / 'abi_scan_times.parquet').scan_time, utc=True).dt.floor('1min')
    pos = pd.Series(np.arange(len(T)), index=T.time)
    v = np.asarray(values, float); rows = []
    for t in st:
        idx = pos.reindex(pd.date_range(t - pd.Timedelta(minutes=7), t + pd.Timedelta(minutes=7), freq='1min')).to_numpy()
        if np.isnan(idx).any():
            continue
        idx = idx.astype(int)
        rows.append((t, v[idx].sum(), T.cv_group.iloc[idx[7]]))
    return pd.DataFrame(rows, columns=['time', 'v', 'g']).set_index('time')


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


def storm_level_split(T, ok, p):
    """10-min log error split into a per-storm offset and the variation around it (storm / within)."""
    blk = T.time.dt.floor('10min')
    D = pd.DataFrame({'b': blk[ok], 'g': T.cv_group[ok], 'y': T.lma[ok], 'p': p[ok], 'n': 1}).groupby('b').agg(
        g=('g', 'first'), y=('y', 'sum'), p=('p', 'sum'), n=('n', 'sum'))
    D = D[(D.n == 10) & (D.y >= 100)]
    e = np.log1p(D.p) - np.log1p(D.y); st = e.groupby(D.g).transform('mean')
    return float(np.sqrt((st ** 2).mean())), float(np.sqrt(((e - st) ** 2).mean()))


def storm_bootstrap(T, pred_a, pred_b, n_boot=1000, seed=0):
    """Bootstrap over storm groups of logRMSE(b) - logRMSE(a) on 10-min blocks. Negative = b better."""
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

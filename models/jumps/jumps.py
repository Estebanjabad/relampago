"""Lightning-jump rule (Schultz et al. 2009 '2-sigma' and the Chronis et al. 2015 3-sigma variant), causal, per cell.

For a cell's per-minute flash counts n(t) (minute t = flashes in [t, t+1)):
  R2(t)     = (n(t) + n(t-1)) / 2                      2-min mean rate, flashes/min
  DFRDT(t)  = (R2(t) - R2(t-2)) / 2                    rate of change, flashes/min/min
  sigma(t)  = std(DFRDT(t-2), ..., DFRDT(t-10)), ddof=1  the previous 10 min (5 non-overlapping values)
  candidate = R2(t) >= act  and  DFRDT(t) > k * sigma(t)   (needs 13 minutes of contiguous history)
Candidates within `merge_min` minutes of the previous candidate of the same cell belong to the same jump; the jump is
time-stamped at its first candidate minute. Candidates at a cell merge (this or the previous minute) are ignored.
Everything at t uses data up to the end of minute t only.
"""
import os

import numpy as np
import pandas as pd

DEFS = {'schultz2': dict(k=2.0, act=10.0), 'chronis3': dict(k=3.0, act=25.0)}
# truth definitions scored downstream; 'sustained2' = schultz2 jumps followed by a lasting rise (truth.py)
TRUTH_DEFS = os.environ.get('RELAMPAGO_JUMP_DEFS', 'schultz2,chronis3,sustained2').split(',')
MIN = 60_000_000_000
HIST = 13


def series_stats(df, rate_col='n_1m', cell_col='cell'):
    """df: one row per (cell, minute) with time_ns. Adds r2, dfrdt, sigma, hist_ok. Rows of a cell must be contiguous
    minutes; a gap restarts the history."""
    df = df.sort_values([cell_col, 'time_ns']).reset_index(drop=True)
    seg = ((df[cell_col] != df[cell_col].shift()) | (df.time_ns - df.time_ns.shift() != MIN)).cumsum()
    g = df[rate_col].groupby(seg)
    df['r2'] = g.transform(lambda s: s.rolling(2).mean())
    df['dfrdt'] = (df.r2 - df.r2.groupby(seg).shift(2)) / 2
    lags = pd.concat([df.dfrdt.groupby(seg).shift(k) for k in (2, 4, 6, 8, 10)], axis=1)
    df['sigma'] = lags.std(axis=1, ddof=1)
    df['hist_ok'] = (df.groupby(seg).cumcount() >= HIST) & lags.notna().all(axis=1)
    df['seg'] = seg
    return df


def candidates(df, k, act, rate_scale=1.0):
    """rate_scale multiplies `act` (e.g. to put a GLM rate on its own threshold)."""
    return df.hist_ok & (df.r2 >= act * rate_scale) & (df.dfrdt > k * df.sigma)


def jumps_from_candidates(df, cand, merge_min=6, cell_col='cell', exclude=None):
    """Return rows (index into df) that start a jump. `exclude` (bool Series) removes candidate minutes."""
    c = cand.copy()
    if exclude is not None:
        c &= ~exclude
    sub = df.loc[c, [cell_col, 'time_ns']]
    if sub.empty:
        return sub.index
    gap = (sub[cell_col] != sub[cell_col].shift()) | ((sub.time_ns - sub.time_ns.shift()) > merge_min * MIN)
    return sub.index[gap.to_numpy()]

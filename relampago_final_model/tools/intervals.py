"""Prediction ranges for the final model: how far from the estimate can the true LMA flash count be?

Ranges come from the model's own out-of-fold errors, leave-one-storm-group-out: for each held-out storm group, the
spread of log errors log(1 + LMA) - log(1 + estimate) on all OTHER groups' 10-min blocks, in the same band of
estimated rate (errors are relatively larger for weak estimates). A storm never sets its own range, so the coverage
reported is honest. Storm totals: the same with each storm's total log ratio, from the other storms.
Run: python -E -P tools/intervals.py     (from relampago_final_model/; needs predictions/final_predictions.parquet)
  -> predictions/final_intervals.parquet (10-min blocks: time, group, lma, pred, lo/hi for 50/80/90%),
     predictions/final_intervals.json (coverage and width overall, for active blocks, per band and per storm)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import metrics as MET  # noqa: E402

LEVELS = (0.5, 0.8, 0.9)
BANDS = [0, 30, 100, 300, 1000, 3000, np.inf]          # estimated LMA flashes per 10 min


def main():
    T = pd.read_parquet(HERE / 'data' / 'minutes.parquet')
    P = pd.read_parquet(HERE / 'predictions' / 'final_predictions.parquet')
    assert (P.time.to_numpy() == T.time.to_numpy()).all()
    ok = P.has_abi.to_numpy()                         # as every score: minutes with an ABI scan
    Tk = T[ok].reset_index(drop=True); pk = P.pred.to_numpy()[ok]
    y10, p10 = MET.block_sums(Tk, Tk.lma, 10), MET.block_sums(Tk, pk, 10)
    B = pd.DataFrame({'group': y10.g, 'lma': y10.v, 'pred': p10.v.clip(lower=0)})
    B = B[(B.lma > 0) | (B.pred >= 1)]               # blocks with lightning in the truth or the estimate
    B['band'] = pd.cut(B.pred, BANDS, right=False, labels=False)
    B['err'] = np.log1p(B.lma) - np.log1p(B.pred)
    for lv in LEVELS:
        B[f'lo{int(lv * 100)}'] = np.nan; B[f'hi{int(lv * 100)}'] = np.nan
    for g in B.group.unique():
        own = B.group == g
        for b in B.band[own].unique():
            ref = B.err[~own & (B.band == b)]
            if len(ref) < 30:                         # too few blocks in this band: use all bands
                ref = B.err[~own]
            rows = own & (B.band == b)
            for lv in LEVELS:
                qlo, qhi = np.quantile(ref, [(1 - lv) / 2, (1 + lv) / 2])
                B.loc[rows, f'lo{int(lv * 100)}'] = np.expm1(np.log1p(B.pred[rows]) + qlo).clip(lower=0)
                B.loc[rows, f'hi{int(lv * 100)}'] = np.expm1(np.log1p(B.pred[rows]) + qhi)

    def summary(D):
        out = {'blocks': int(len(D))}
        for lv in LEVELS:
            k = int(lv * 100); inside = (D.lma >= D[f'lo{k}']) & (D.lma <= D[f'hi{k}'])
            fac = (np.log1p(D[f'hi{k}']) - np.log1p(D[f'lo{k}']))
            out[f'{k}%'] = dict(coverage=round(float(inside.mean()), 3),
                                width_factor_median=round(float(np.exp(np.median(fac))), 2),
                                below=round(float((D.lma < D[f'lo{k}']).mean()), 3), above=round(float((D.lma > D[f'hi{k}']).mean()), 3))
        return out
    res = {'all_blocks': summary(B), 'active_blocks_(>=100_LMA_per_10min)': summary(B[B.lma >= 100]),
           'per_band': {f'{BANDS[b]:g}-{BANDS[b + 1]:g} est. per 10 min': summary(B[B.band == b]) for b in range(len(BANDS) - 1)}}
    act = B[B.lma >= 100]
    cov80 = act.groupby('group').apply(lambda D: ((D.lma >= D.lo80) & (D.lma <= D.hi80)).mean(), include_groups=False)
    n = act.groupby('group').size(); cov80 = cov80[n >= 6]
    res['per_storm_80%_coverage_active'] = dict(storms=int(len(cov80)), median=round(float(cov80.median()), 3),
                                                 p10=round(float(cov80.quantile(.1)), 3), p90=round(float(cov80.quantile(.9)), 3),
                                                 under_50pct=int((cov80 < 0.5).sum()))
    # storm totals (groups with >= 5000 LMA flashes, as the storm-total score)
    G = pd.DataFrame({'lma': Tk.lma.groupby(Tk.cv_group).sum(), 'pred': pd.Series(pk).groupby(Tk.cv_group.to_numpy()).sum()})
    G = G[G.lma >= 5000]; G['lr'] = np.log(G.pred / G.lma)
    st = {}
    for lv in LEVELS:
        k = int(lv * 100); inside, fac = [], []
        for g in G.index:
            q = np.quantile(-G.lr.drop(g), [(1 - lv) / 2, (1 + lv) / 2])      # truth / estimate of the other storms
            inside.append(np.exp(q[0]) <= np.exp(-G.lr[g]) <= np.exp(q[1])); fac.append(np.exp(q[1] - q[0]))
        st[f'{k}%'] = dict(coverage=round(float(np.mean(inside)), 3), width_factor_median=round(float(np.median(fac)), 2),
                           range_around_estimate=[round(float(np.exp(np.quantile(-G.lr, (1 - lv) / 2))), 2),
                                                  round(float(np.exp(np.quantile(-G.lr, (1 + lv) / 2))), 2)])
    res['storm_totals'] = dict(storms=int(len(G)), **st)
    B.reset_index().rename(columns={'k': 'time'}).to_parquet(HERE / 'predictions' / 'final_intervals.parquet')
    (HERE / 'predictions' / 'final_intervals.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

"""10-minute lightning nowcast per 6-km GLM object: the object's mean LMA flash rate over the next 10 min (t+1..t+10),
issued every minute, from satellite data only, with a calibrated range. Joins the flash-rate model (how much now) and
the rise forecast (how much it will change).

Target  log1p(fut), fut = object's true LMA mean over t+1..t+10 (surge.build); same eligible rows as surge.py.
Flash-rate estimates: abl_jnest<k> (never trained on outer fold k), so every estimate used for fold k is out-of-fold.
Forecasters
  est_persist   the flash-rate model's estimate, mean over the last 10 min, assumed to stay (operational baseline)
  est_x_rise    est_persist x the rise forecast's median (surge_rise.py; rise trained on true-LMA ratios)
  nowcast       LightGBM quantile regression (13 levels, CDF recalibrated with inner-CV PIT on the training storms) on
                the object features (as surge.py) + the flash-rate estimate's level and trend
  lma_persist   the TRUE LMA mean over the last 10 min (reference: what a perfect estimator would give if nothing changed)
Scores  typical error (exp of mean |log1p error|), R2 of log1p, median |error| in flashes/min; all / big objects
        (n_win >= 20) / minutes before a rise (fut >= 1.5 x past and >= 10) / before a fall (fut <= past / 1.5);
        bias during rises (median forecast / actual); 80 % range coverage.
Outputs models/cache/jumps/surge/nowcast/{summary.json, oof.parquet}.
Run: python -P models/jumps/nowcast.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd

import detect as D
import classifier as CL
import surge as SG
from surge_rise import LEVELS, GBMQ, prob_ge

OUT = D.CACHE / 'surge' / 'nowcast'


def qfit(Xtr, ytr, Xte):
    Q = np.empty((len(Xte), len(LEVELS)))
    for j, a in enumerate(LEVELS):
        Q[:, j] = lgb.LGBMRegressor(objective='quantile', alpha=float(a), **GBMQ, random_state=0).fit(Xtr, ytr).predict(Xte)
    return np.sort(Q, axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S, base = SG.build()
    S = S.merge(D.glm_objects()[['cell', 'time_ns', 'n_win']], on=['cell', 'time_ns'], how='left', suffixes=('', '_g'))
    elig = S.eligible.to_numpy()
    order = np.lexsort((S.time_ns.to_numpy()[elig], S.seg.to_numpy()[elig]))
    rows = np.flatnonzero(elig)[order]                       # eligible rows of S, sorted by seg, time
    E = S.iloc[rows].reset_index(drop=True)
    y = np.log1p(E.fut.to_numpy())
    fold = E.fold.to_numpy()
    R = pd.read_parquet(D.CACHE / 'surge' / 'rise' / 'oof.parquet', columns=['seg', 'time_ns', 'c50'])
    rise50 = E[['seg', 'time_ns']].merge(R, on=['seg', 'time_ns'], how='left').c50.to_numpy()
    est10 = np.full(len(E), np.nan)
    Qn = np.full((len(E), len(LEVELS)), np.nan); U = np.full(len(E), np.nan); Qc = np.full_like(Qn, np.nan)
    pcols = None
    for k in range(5):
        P = CL.add_pred(S, k)                                 # estimator never trained on fold k
        P['est10'] = SG.window_sums(S.assign(pp=P.p_pred.to_numpy()), 'pp', -9, 0) / 10
        P['est_log10'] = np.log1p(P.est10); P['est_log_now'] = np.log1p(P.p_r2)
        P = P.iloc[rows].reset_index(drop=True)
        pcols = [c for c in P.columns if c != 'est10']
        va = fold == k; tr = ~va
        est10[va] = P.est10.to_numpy()[va]
        X = pd.concat([E[base], P[pcols]], axis=1)
        Qn[va] = qfit(X[tr], y[tr], X[va])
        # inner CV on the training storms -> PIT values -> recalibration map
        Qi = np.full((tr.sum(), len(LEVELS)), np.nan); ftr = fold[tr]; Xtr = X[tr].reset_index(drop=True); ytr = y[tr]
        for j in [f for f in range(5) if f != k]:
            iv = ftr == j
            Qi[iv] = qfit(Xtr[~iv], ytr[~iv], Xtr[iv])
        u_in = np.sort(1 - prob_ge(Qi, ytr))
        U[va] = np.searchsorted(u_in, 1 - prob_ge(Qn[va], y[va]), side='right') / len(u_in)
        raw_lv = np.quantile(u_in, LEVELS)
        for i in np.flatnonzero(va):
            Qc[i] = np.interp(raw_lv, LEVELS, Qn[i])
        print(f'  fold {k} done', flush=True)
    med = Qc[:, list(LEVELS).index(0.5)]
    fc = {'est_persist': np.log1p(est10),
          'est_x_rise': np.log1p(np.maximum((est10 + 1) * np.exp(rise50) - 1, 0)),
          'nowcast': med,
          'lma_persist': np.log1p(E.past.to_numpy())}
    names = {'est_persist': 'Flash-rate estimate, stays the same', 'est_x_rise': 'Estimate x rise forecast',
             'nowcast': 'Nowcast (LightGBM)', 'lma_persist': 'True LMA, stays the same (ref)'}
    fut, past = E.fut.to_numpy(), E.past.to_numpy()
    subsets = {'all': np.ones(len(E), bool), 'big': (E.n_win >= 20).to_numpy(),
               'before a rise': (fut >= 1.5 * past) & (fut >= 10), 'before a fall': (fut <= past / 1.5) & (past >= 10)}
    res = {'samples': int(len(E)), 'scores': {}, 'coverage': {}}
    print(f'\nnowcast of the next-10-min LMA mean, {len(E)} object-minutes')
    print(f'{"subset":14s} {"n":>6s} {"forecaster":38s} {"err x":>6s} {"R2":>6s} {"|err| fl/min":>12s} {"fc/actual":>9s}')
    for sname, m in subsets.items():
        for k, p in fc.items():
            e = p[m] - y[m]
            r = dict(n=int(m.sum()), err_factor=round(float(np.exp(np.mean(np.abs(e)))), 3),
                     r2=round(float(1 - np.mean(e ** 2) / np.var(y[m])), 3),
                     abs_err_flmin=round(float(np.median(np.abs(np.expm1(p[m]) - fut[m]))), 2),
                     ratio_median=round(float(np.median((np.expm1(p[m]) + 1) / (fut[m] + 1))), 3))
            res['scores'][f'{sname}|{k}'] = r
            print(f'{sname:14s} {r["n"]:6d} {names[k]:38s} {r["err_factor"]:6.2f} {r["r2"]:6.3f} {r["abs_err_flmin"]:12.2f} {r["ratio_median"]:9.2f}')
    for lo_, hi_ in ((0.1, 0.9), (0.05, 0.95)):
        cov = (U >= lo_) & (U <= hi_)
        res['coverage'][f'{lo_}-{hi_}'] = dict(all=round(float(cov.mean()), 3), big=round(float(cov[subsets['big']].mean()), 3),
                                              rise=round(float(cov[subsets['before a rise']].mean()), 3))
        print(f'range {lo_:.2f}-{hi_:.2f}: contains the truth {cov.mean():.3f} (target {hi_ - lo_:.2f}); big {cov[subsets["big"]].mean():.3f}; '
              f'before a rise {cov[subsets["before a rise"]].mean():.3f}')
    res['names'] = names
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1))
    pd.DataFrame({'seg': E.seg, 'cell': E.cell, 'time_ns': E.time_ns, 'cv_group': E.cv_group, 'fut': fut, 'past': past,
                  'est10': est10, 'n_win': E.n_win, **{f'n{int(a * 100):02d}': np.expm1(Qc[:, j]) for j, a in enumerate(LEVELS)},
                  'est_x_rise': np.expm1(fc['est_x_rise']), 'pit': U}).to_parquet(OUT / 'oof.parquet')


if __name__ == '__main__':
    main()

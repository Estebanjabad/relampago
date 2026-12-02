"""Forecast HOW MUCH a storm object's LMA flash rate will rise in the next 10 min (quantile regression), per 6-km GLM
object-minute, instead of a yes/no surge at one threshold.

Target  z = log((fut + 1) / (past + 1)),  fut / past = object's true LMA mean over t+1..t+10 / t-9..t (surge.build);
        the rise factor shown is exp(z).
Samples surge.py eligible rows (age >= 10 min, >= 3 GLM flashes in the window, no merge around).
Model   LightGBM quantile regression at LEVELS (one model per level, same object features as surge.py gbm_nopred), outer
        5-fold storm CV (outer_folds.csv); quantiles sorted per row (no crossing); forecast CDF recalibrated with the
        inner-CV PIT values of the training storms (Kuleshov et al. 2018), saved as calibrated quantiles c<level>. P(z >= c) from the piecewise-linear
        CDF through the quantiles, exponential tails beyond the outer levels.
Baselines  persistence (z = 0); linear regression on the GLM-trend features; linear on the TRUE LMA trend (reference).
Scores  point: MAE of the median, Spearman and R2 of the median vs actual z, on all and on big objects (n_win >= 20);
        intervals: coverage of 10-90 % and 25-75 %; surges: AUC / AP of P(rise >= r) for r = 1.5, 2, 3 (and fut >= 10)
        against the dedicated surge classifiers (surge.py out-of-fold, same rows), and surges warned at <= 0.5 / 1 / 2
        wrong alerts per active hour (best threshold over all storms, the same for both).
Outputs models/cache/jumps/surge/rise/{summary.json, oof.parquet}.
Run: python -P models/jumps/surge_rise.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import detect as D
import classifier as CL
import surge as SG

OUT = D.CACHE / 'surge' / 'rise'
LEVELS = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98])
GBMQ = {k: v for k, v in CL.GBM.items() if k != 'objective'}


def prob_ge(Q, c):
    """P(z >= c) per row from sorted quantiles Q (n, len(LEVELS)); exponential tails outside the outer levels."""
    c = np.broadcast_to(np.asarray(c, float), (len(Q),))
    out = np.empty(len(Q))
    lo, hi = Q[:, 0], Q[:, -1]
    s_hi = np.maximum((Q[:, -1] - Q[:, -3]) / np.log((1 - LEVELS[-3]) / (1 - LEVELS[-1])), 1e-3)
    s_lo = np.maximum((Q[:, 2] - Q[:, 0]) / np.log(LEVELS[2] / LEVELS[0]), 1e-3)
    up = c >= hi; dn = c <= lo; mid = ~(up | dn)
    out[up] = (1 - LEVELS[-1]) * np.exp(-(c[up] - hi[up]) / s_hi[up])
    out[dn] = 1 - LEVELS[0] * np.exp(-(lo[dn] - c[dn]) / s_lo[dn])
    for i in np.flatnonzero(mid):
        out[i] = 1 - np.interp(c[i], Q[i], LEVELS)
    return out


def linreg():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LinearRegression())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S, base = SG.build()
    E = S[S.eligible].sort_values(['seg', 'time_ns']).reset_index(drop=True)
    E['g_logr2'] = np.log1p(E.g_r2); E['lma_logpast'] = np.log1p(E.past)
    E = E.merge(D.glm_objects()[['cell', 'time_ns', 'n_win']], on=['cell', 'time_ns'], how='left', suffixes=('', '_g'))
    z = np.log((E.fut.to_numpy() + 1) / (E.past.to_numpy() + 1))
    fold = E.fold.to_numpy()
    Q = np.full((len(E), len(LEVELS)), np.nan)
    lin = {'glm_trend': ['g_logr2', 'g_rise10', 'g_rise4', 'g_z_floor'], 'lma_past': ['lma_logpast', 'lma_rise']}
    zl = {k: np.full(len(E), np.nan) for k in lin}
    U = np.full(len(E), np.nan)          # calibrated CDF value of the actual z (PIT); uniform if the ranges are honest
    ucal = {}
    for k in range(5):
        va = fold == k; tr = ~va
        for j, a in enumerate(LEVELS):
            m = lgb.LGBMRegressor(objective='quantile', alpha=float(a), **GBMQ, random_state=0).fit(E.loc[tr, base], z[tr])
            Q[va, j] = m.predict(E.loc[va, base])
        # recalibration of the forecast CDF (Kuleshov et al. 2018) from inner CV on the training storms only
        Qi = np.full((tr.sum(), len(LEVELS)), np.nan); ftr = fold[tr]; Etr = E[tr].reset_index(drop=True); ztr = z[tr]
        for jf in [f for f in range(5) if f != k]:
            iv = ftr == jf
            for j, a in enumerate(LEVELS):
                m = lgb.LGBMRegressor(objective='quantile', alpha=float(a), **GBMQ, random_state=0).fit(Etr.loc[~iv, base], ztr[~iv])
                Qi[iv, j] = m.predict(Etr.loc[iv, base])
        u_in = np.sort(1 - prob_ge(np.sort(Qi, axis=1), ztr))
        ucal[k] = u_in
        U[va] = np.searchsorted(u_in, 1 - prob_ge(np.sort(Q[va], axis=1), z[va]), side='right') / len(u_in)
        for name, cols in lin.items():
            zl[name][va] = linreg().fit(E.loc[tr, cols], z[tr]).predict(E.loc[va, cols])
        print(f'  fold {k} done', flush=True)
    Q = np.sort(Q, axis=1)
    med = Q[:, LEVELS.tolist().index(0.5)]
    big = (E.n_win >= 20).to_numpy()
    res = {'samples': int(len(E)), 'levels': LEVELS.tolist(), 'point': {}, 'coverage': {}, 'surges': {}}
    print(f'\nrise forecast, {len(E)} object-minutes; actual rise factor exp(z): median {np.exp(np.median(z)):.2f}, '
          f'10-90% {np.exp(np.percentile(z, 10)):.2f}-{np.exp(np.percentile(z, 90)):.2f}')
    print(f'{"subset":8s} {"forecaster":22s} {"MAE(z)":>7s} {"Spearman":>9s} {"R2":>6s}')
    for sub, m in (('all', np.ones(len(E), bool)), ('big', big)):
        for name, p in (('persistence (no change)', np.zeros(len(E))), ('GLM trend, linear', zl['glm_trend']),
                        ('LMA trend, linear (ref)', zl['lma_past']), ('LightGBM median', med)):
            mae = float(np.mean(np.abs(p[m] - z[m])))
            sp = float(spearmanr(p[m], z[m]).correlation) if np.std(p[m]) > 0 else float('nan')
            r2 = float(1 - np.mean((p[m] - z[m]) ** 2) / np.var(z[m]))
            res['point'][f'{sub}|{name}'] = dict(mae=round(mae, 3), spearman=round(sp, 3), r2=round(r2, 3))
            print(f'{sub:8s} {name:22s} {mae:7.3f} {sp:9.3f} {r2:6.3f}')
    U0 = 1 - prob_ge(Q, z)             # raw CDF value of the actual z
    for lo_, hi_ in ((0.1, 0.9), (0.2, 0.8), (0.3, 0.7), (0.05, 0.95)):
        for tag, u in (('raw', U0), ('calibrated', U)):
            cov = (u >= lo_) & (u <= hi_)
            res['coverage'][f'{tag}|{lo_}-{hi_}'] = dict(all=round(float(cov.mean()), 3), big=round(float(cov[big].mean()), 3),
                                                        by_fold=[round(float(cov[fold == k].mean()), 3) for k in range(5)])
            print(f'{tag:10s} range {lo_:.2f}-{hi_:.2f}: contains the truth {cov.mean():.3f} (target {hi_ - lo_:.2f}), big objects '
                  f'{cov[big].mean():.3f}, by fold {[round(float(cov[fold == k].mean()), 2) for k in range(5)]}')
    # surges at several thresholds: one rise model vs the dedicated classifiers
    H = D.active_hours()
    SG.THRS = np.round(np.concatenate([np.arange(0.005, 0.1, 0.005), np.arange(0.1, 0.9, 0.01)]), 3)
    print(f'\n{"surge":10s} {"forecaster":24s} {"AUC":>6s} {"AUC big":>8s} {"AP":>6s}  warned at <=0.5 / 1 / 2 wrong/h')
    oofs = {}
    for r in (1.5, 2.0, 3.0):
        y = (E.fut.to_numpy() >= r * E.past.to_numpy()) & (E.fut.to_numpy() >= 10)
        p_rise = prob_ge(Q, np.log(r))
        oofs[f'p_rise_ge{r:g}'] = p_rise
        C = pd.read_parquet(D.CACHE / 'surge' / f'r{r:g}_m10' / 'oof.parquet', columns=['seg', 'time_ns', 'y', 'p_gbm_nopred'])
        C = E[['seg', 'time_ns']].merge(C, on=['seg', 'time_ns'], how='left')
        assert (C.y.to_numpy() == y).all()
        Ey = E.assign(y=y)
        ev = SG.Events(Ey, H)
        for name, p in (('rise model P(>= r)', p_rise), ('dedicated classifier', C.p_gbm_nopred.to_numpy())):
            cur = ev.curve(p)
            pods = [float(cur[cur.wrong_per_h <= b].pod.max()) for b in (0.5, 1.0, 2.0)]
            row = dict(auc=round(float(roc_auc_score(y, p)), 3), auc_big=round(float(roc_auc_score(y[big], p[big])), 3),
                       ap=round(float(average_precision_score(y, p)), 3), warned=[round(v, 3) for v in pods])
            res['surges'][f'{r:g}x|{name}'] = row
            print(f'{r:g}x/10    {name:24s} {row["auc"]:6.3f} {row["auc_big"]:8.3f} {row["ap"]:6.3f}  '
                  + ' / '.join(f'{v:.2f}' for v in pods))
    # does the forecast rise separate what follows?  actual rise by forecast-median bins
    bins = pd.cut(np.exp(med), [0, 0.5, 0.8, 1.0, 1.25, 1.6, 2.5, 100])
    T = pd.DataFrame({'bin': bins, 'actual': np.exp(z), 'big': big}).groupby('bin', observed=True).actual.agg(
        n='size', median='median', p10=lambda s: s.quantile(0.1), p90=lambda s: s.quantile(0.9),
        share_ge2=lambda s: (s >= 2).mean())
    print('\nactual rise factor by forecast median rise:'); print(T.round(2).to_string())
    res['by_forecast'] = T.round(3).reset_index().astype({'bin': str}).to_dict('records')
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1))
    # calibrated quantiles per row for display: level a -> raw CDF level whose inner-CV frequency is a
    Qc = np.full_like(Q, np.nan)
    for k in range(5):
        va = fold == k
        raw_lv = np.quantile(ucal[k], LEVELS)
        for i in np.flatnonzero(va):
            Qc[i] = np.interp(raw_lv, LEVELS, Q[i])
    pd.DataFrame({'seg': E.seg, 'cell': E.cell, 'time_ns': E.time_ns, 'cv_group': E.cv_group, 'past': E.past, 'fut': E.fut,
                  'n_win': E.n_win, 'z': z, **{f'q{int(a * 100):02d}': Q[:, j] for j, a in enumerate(LEVELS)},
                  'z_glm_lin': zl['glm_trend'], 'pit': U,
                  **{f'c{int(a * 100):02d}': Qc[:, j] for j, a in enumerate(LEVELS)}, **oofs}).to_parquet(OUT / 'oof.parquet')


if __name__ == '__main__':
    main()

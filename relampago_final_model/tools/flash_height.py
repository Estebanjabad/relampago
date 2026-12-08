"""Stage 1: can flash altitude (hence the cloud depth above the flashes) be predicted from GLM + ABI + ERA5?
LOSO LightGBM on object-minutes with >= 5 LMA flashes; storm-day check against the final model's misses.
Run: python -E -P tools/flash_height.py  (from relampago_final_model/)"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.stats as SS

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'tools'))
import final_model as FM  # noqa: E402
import metrics as MET  # noqa: E402
import object_extras as X  # noqa: E402

T, O = FM.T, FM.O.copy()
cx, cy = X.positions(O)
O = O.join(X.abi_hints(O, cx, cy)); O = O.join(X.era5_env(O, cx, cy, O.h_mintb))
alt, nl = X.lma_altitude(O); O['alt'], O['nl'] = alt, nl
O.loc[:, X.HINTS + X.ENV].to_parquet(HERE / 'predictions' / 'object_extras.parquet')
O[['alt', 'nl']].to_parquet(HERE / 'predictions' / 'object_lma_altitude.parquet')
print('altitude rows (>= 5 LMA):', int((nl >= 5).sum()), '| median km', round(float(np.nanmedian(alt[nl >= 5])), 2), flush=True)
P = dict(objective='l2', learning_rate=0.05, n_estimators=300, num_leaves=15, min_child_samples=200, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=16, verbosity=-1, random_state=0)
sets = {'GLM+ABI (50 inputs)': FM.F_ABI, '+ cold-cloud hints': FM.F_ABI + X.HINTS, '+ hints + ERA5': FM.F_ABI + X.HINTS + X.ENV,
        'ERA5 + cloud top only': X.ENV + ['h_mintb']}
row_of = O.trow.to_numpy(); use = nl >= 5
final = pd.read_parquet(HERE / 'predictions' / 'final_predictions.parquet').pred.to_numpy()
T['day'] = (T.time.dt.tz_convert(None) - pd.Timedelta(hours=12)).dt.strftime('%m-%d')
O['day'] = T.day.to_numpy()[row_of]
r = pd.DataFrame({'lma': T.groupby('day').lma.sum(), 'pred': pd.Series(final, index=T.index).groupby(T.day).sum()})
r = r[r.lma >= 500]; r['miss'] = np.log(r.lma / r.pred)                     # > 0: model too low
res = {}
for name, F in sets.items():
    oof = np.full(len(O), np.nan)
    for g, tr, va in MET.logo_splits(T):
        itr, iva = np.isin(row_of, tr), np.isin(row_of, va)
        if not iva.any():
            continue
        m = lgb.LGBMRegressor(**P).fit(O.loc[itr & use, F], O.alt[itr & use], sample_weight=np.sqrt(O.nl[itr & use]))
        oof[iva] = m.predict(O.loc[iva, F])
    O['p'] = oof; u = O[use]
    w = np.sqrt(u.nl); r2 = 1 - np.sum(w * (u.alt - u.p) ** 2) / np.sum(w * (u.alt - np.average(u.alt, weights=w)) ** 2)
    d = u.groupby('day').apply(lambda q: pd.Series({'alt': np.average(q.alt, weights=q.nl), 'p': np.average(q.p, weights=q.nl),
                                                    'top': np.average(q.e_ztop_est.fillna(q.e_ztop_est.median()), weights=q.nl)}))
    d = d.join(r, how='inner'); d['depth'] = d.top - d.alt; d['pdepth'] = d.top - d.p
    res[name] = dict(object_R2=round(float(r2), 3), day_corr_alt=round(float(SS.spearmanr(d.alt, d.p)[0]), 2),
                     day_spearman_pred_depth_vs_miss=round(float(SS.spearmanr(d.pdepth, d.miss)[0]), 2),
                     day_spearman_true_depth_vs_miss=round(float(SS.spearmanr(d.depth, d.miss)[0]), 2),
                     day_spearman_true_alt_vs_miss=round(float(SS.spearmanr(d.alt, d.miss)[0]), 2), days=len(d))
    print(name, res[name], flush=True)
    O[f'oof_alt_{len(res)}'] = oof
(HERE / 'predictions' / 'flash_height.json').write_text(json.dumps(res, indent=1))
O[[c for c in O.columns if c.startswith('oof_alt_')]].to_parquet(HERE / 'predictions' / 'flash_height_oof.parquet')

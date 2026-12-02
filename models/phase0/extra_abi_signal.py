"""Strategy 4 feasibility: do the extra ABI channels explain the error that is left in iteration 14?

On active 10-min blocks (LMA >= 100): residual r = log1p(it14) - log1p(LMA). For each new regional feature (block mean):
correlation with r overall, between storms (storm means) and within storms (demeaned). Then a LOSO residual correction
(LightGBM on the new features + solar zenith + log it14) to see how much logRMSE they can buy, against the same
correction with the old ABI features only.

python -P models/phase0/extra_abi_signal.py <tag>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import abi_extra_features as X  # noqa: E402

tag = sys.argv[1]
T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
p = pd.read_parquet(ROOT / 'models' / 'preds' / f'it12_{tag}.parquet').pred.to_numpy()
XF = X.regional(T); new = list(XF.columns)
old = ['abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'abi_cells_min_le_60', 'abi_cells_min_le_70', 'd_abi_min_tb',
       'abi_tb_at_glm', 'abi_min_tb_at_glm']
D = pd.concat([T[['time', 'cv_group', 'lma', 'glm', 'solar_zenith', 'abi_age_min'] + old], XF], axis=1).assign(p=p, n=1)
D = D[D.abi_age_min.notna()]
D['blk'] = D.time.dt.floor('10min')
agg = {c: 'mean' for c in old + new + ['solar_zenith']}
agg.update(lma='sum', glm='sum', p='sum', n='sum', cv_group='first')
B = D.groupby('blk').agg(agg)
B = B[(B.n == 10) & (B.lma >= 100)].copy()
B['r'] = np.log1p(B.p) - np.log1p(B.lma)
B['log_p'] = np.log1p(B.p); B['day'] = (B.solar_zenith < 90).astype(float)
print(f'{len(B)} active blocks, {B.cv_group.nunique()} storms; scans with extra channels cover '
      f'{B[new[0]].notna().mean():.3f} of them | it14 logRMSE {np.sqrt((B.r ** 2).mean()):.3f}')
sm = B.groupby('cv_group').r.transform('mean')
rows = []
for c in new + old:
    v = B[c]; ok = v.notna()
    vs = v.groupby(B.cv_group).transform('mean')
    S = pd.DataFrame({'r': B.r, 'v': v, 'g': B.cv_group})[ok].groupby('g').mean()
    rows.append({'feature': c, 'new': c in new, 'corr_all': np.corrcoef(B.r[ok], v[ok])[0, 1],
                 'corr_between_storms': np.corrcoef(S.r, S.v)[0, 1],
                 'corr_within_storm': np.corrcoef((B.r - sm)[ok], (v - vs)[ok])[0, 1]})
pd.set_option('display.width', 200)
print(pd.DataFrame(rows).set_index('feature').round(3).to_string())

# day vs night split for the 3.9-um feature (its meaning changes with sunlight)
for flag, name in ((1.0, 'day'), (0.0, 'night')):
    s = B[B.day == flag]
    ok = s.x_d0713.notna()
    if ok.sum() > 30:
        print(f'{name}: corr(r, d0713) {np.corrcoef(s.r[ok], s.x_d0713[ok])[0, 1]:+.3f} over {ok.sum()} blocks')


def loso(feats):
    pr = np.zeros(len(B))
    for g in B.cv_group.unique():
        va = (B.cv_group == g).to_numpy()
        m = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, reg_lambda=5, verbose=-1).fit(B.loc[~va, feats], B.r[~va])
        pr[va] = m.predict(B.loc[va, feats])
    e = B.r - pr
    st = e.groupby(B.cv_group).transform('mean')
    return np.sqrt((e ** 2).mean()), np.sqrt((st ** 2).mean()), np.sqrt(((e - st) ** 2).mean())


base = (np.sqrt((B.r ** 2).mean()), np.sqrt((sm ** 2).mean()), np.sqrt(((B.r - sm) ** 2).mean()))
print('\nLOSO residual correction of it14 -> logRMSE total / storm-level / within-storm')
print(f'  none (it14)                 {base[0]:.3f} / {base[1]:.3f} / {base[2]:.3f}')
for name, f in [('old ABI features', old + ['solar_zenith', 'log_p']), ('new channels', new + ['solar_zenith', 'log_p']),
                ('old + new', old + new + ['solar_zenith', 'log_p'])]:
    a = loso(f); print(f'  {name:27s} {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f}')

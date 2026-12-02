"""Radar-only flash model: regional LMA flashes per minute from RMA1 radar alone (no GLM, no ABI).

Idea: GLM-dim storms are missed because the GLM-based models scale GLM. A model that never sees GLM cannot go blind
with it; precipitation-ice mass / graupel volume are known flash-rate predictors. Used alone and blended with 17a.

Per radar volume (latest full volume that ended <= 12 min before the end of the minute), over the 100-km LMA circle:
  - ice mass, graupel volume (>= 35 / 30 dBZ above -10 C), ZDR and KDP column volumes, summed in 3 range rings from the
    LMA centre (0-40, 40-70, 70-100 km: LMA sensitivity falls with range)
  - max 30/40-dBZ tops, also relative to the -40 / -10 C levels; number of cells whose 30-dBZ top is above -40 C,
    40-dBZ top above -20 C, with any graupel; 0 C height
  - change vs the previous volume (when 4-12 min apart): log ice, log graupel, max top
  - age of the volume
plus the LMA network state (working stations), which sets the truth level. LightGBM Tweedie, 3 seeds, LOSO CV.

python -P models/radar_only.py [tag]  -> models/preds/radar_only_<tag>.parquet  (time, pred, pred_full_network)
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lma_network as NW  # noqa: E402
import relampago_lib as R  # noqa: E402
import relampago_radar as RR  # noqa: E402

MIN = 60_000_000_000
GBM = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=400, num_leaves=15,
           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=16,
           verbosity=-1)


def volume_features():
    z = RR.load_cache()
    c = -R.RADIUS_KM + (np.arange(R.NB) + 0.5) * R.BASE_CELL_KM
    CY, CX = np.meshgrid(c, c, indexing='ij'); dist = np.hypot(CX, CY)
    rings = {'r0': dist < 40, 'r1': (dist >= 40) & (dist < 70), 'r2': (dist >= 70) & (dist <= R.RADIUS_KM)}
    circle = dist <= R.RADIUS_KM
    h0, h10, h20, h40 = (z['iso'][:, i][:, None, None] for i in range(4))
    F = {}
    for f, short in [('ice_mass_kg', 'ice'), ('vol35_m10_km3', 'v35'), ('vol30_m10_km3', 'v30'),
                     ('zdrcol_km3', 'zdr'), ('kdpcol_km3', 'kdp')]:
        a = z[f] / (1e6 if short == 'ice' else 1)                           # ice in kt
        for rn, m in rings.items():
            F[f'{short}_{rn}'] = np.log1p(a[:, m].sum(1))
        F[f'{short}_all'] = np.log1p(a[:, circle].sum(1))
    t30 = np.where(circle, z['top30_km'], np.nan); t40 = np.where(circle, z['top40_km'], np.nan)
    with np.errstate(all='ignore'):
        F['top30_max'] = np.nanmax(t30.reshape(len(t30), -1), 1); F['top40_max'] = np.nanmax(t40.reshape(len(t40), -1), 1)
        F['top30_p90'] = np.nanpercentile(t30.reshape(len(t30), -1), 90, axis=1)
    F['top30_m40'] = F['top30_max'] - z['iso'][:, 3]; F['top40_m10'] = F['top40_max'] - z['iso'][:, 1]
    F['n_top30_above_m40'] = ((t30 > h40) & circle).sum((1, 2)); F['n_top40_above_m20'] = ((t40 > h20) & circle).sum((1, 2))
    F['n_graupel_cells'] = ((z['vol35_m10_km3'] > 0) & circle).sum((1, 2))
    F['h0'] = z['iso'][:, 0]
    V = pd.DataFrame(F); V['t'] = z['times']
    gap = np.r_[np.nan, np.diff(V.t.to_numpy()) / MIN]; ok = (gap >= 4) & (gap <= 12)
    for col in ['ice_all', 'v35_all', 'top30_max']:
        V['d_' + col] = np.where(ok, V[col].diff(), np.nan)
    return V


def minute_features(T, V, max_age_min=12):
    st = V.t.to_numpy(); end = T.time.astype('int64').to_numpy() + MIN
    pos = np.searchsorted(st, end, side='right') - 1
    age = (end - st[np.clip(pos, 0, None)]) / MIN; ok = (pos >= 0) & (age <= max_age_min)
    X = V.drop(columns='t').iloc[np.clip(pos, 0, None)].reset_index(drop=True)
    X.loc[~ok, :] = np.nan; X['vol_age'] = np.where(ok, age, np.nan)
    return X, ok


def main(tag='drop'):
    t0 = time.time()
    T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
    V = volume_features(); X, ok = minute_features(T, V)
    X = pd.concat([X, NW.per_minute(T)[NW.COLS].reset_index(drop=True)], axis=1)
    feats = list(X.columns)
    Tm, Xm = T[ok].reset_index(drop=True), X[ok].reset_index(drop=True); y = Tm.lma.to_numpy(float)
    Xf = Xm.assign(**NW.FULL_NETWORK)
    print(f'{len(V)} volumes; minutes with radar {ok.sum()} ({ok.mean():.3f}); {len(feats)} features', flush=True)
    p = np.zeros(len(Tm)); pf = np.zeros(len(Tm))
    for g, tr, va in R.logo_splits(Tm):
        for s in (0, 1, 2):
            m = lgb.LGBMRegressor(**GBM, random_state=s).fit(Xm.iloc[tr], y[tr])
            p[va] += m.predict(Xm.iloc[va]) / 3; pf[va] += m.predict(Xf.iloc[va]) / 3
    imp = pd.Series(m.booster_.feature_importance('gain'), feats).sort_values(ascending=False)
    print('top features (gain share, last fold):', (imp / imp.sum()).head(10).round(3).to_dict())
    out = pd.DataFrame({'time': T.time, 'pred': np.nan, 'pred_full_network': np.nan})
    out.loc[ok, 'pred'] = p; out.loc[ok, 'pred_full_network'] = pf
    f = ROOT / 'models' / 'preds' / f'radar_only_{tag}.parquet'; out.to_parquet(f)
    print(f'saved {f} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main(*sys.argv[1:])

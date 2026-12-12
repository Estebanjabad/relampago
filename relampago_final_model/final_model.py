"""RELAMPAGO final model: LMA flash rate within 100 km of the Cordoba LMA, estimated from GOES-16 GLM + ABI.

python final_model.py            (about 4 minutes on 16 cores)
  -> predictions/final_predictions.parquet  (time, pred, has_abi): out-of-fold LMA flashes per minute
  -> prints the scores and the check against predictions/reference_predictions.parquet

What it does (same code as pipeline_source/models/it7_objects_l2.py run() + pipeline_source/models/ablate.py, final
settings: 1 seed, simple background model, 50 / 38 features):
  1. Unit = (minute, storm object). A storm object is a cluster of GLM flashes from the last 10 minutes, tracked from
     minute to minute (data/objects.parquet). Target = LMA flashes assigned to that object in that minute.
  2. Two LightGBM Tweedie regressions, averaged:
       offset model: starts from log(k * GLM rate of the last 2 min), k = LMA/GLM ratio of the training storms, and
                     learns a multiplicative correction
       plain model:  learns the count directly
  3. Background: LMA flashes with no GLM object nearby (~1%), per minute, from the regional 10-min GLM count only.
  4. Regional rate per minute = sum over objects + background.
  5. Minutes with an ABI scan <= 20 min old use the 50-feature model, other minutes the 38-feature GLM-only model.
  6. Everything is leave-one-storm-group-out: each storm group (convective day, 15-15 UTC) is predicted by models
     trained on the other groups, with a 60-min gap around it. All scores are out of sample.
"""
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import metrics as MET

HERE = Path(__file__).resolve().parent
D = HERE / 'data'

GBM = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=300, num_leaves=15,
           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=16, verbosity=-1)
BGP = dict(objective='tweedie', tweedie_variance_power=1.5, learning_rate=0.05, n_estimators=150, num_leaves=7,
           min_child_samples=300, n_jobs=16, verbosity=-1)
EPS = 0.25                 # added to the 2-min GLM rate in the offset, so objects with 0 GLM flashes still get a value
SEEDS = (0,)
BG_FEATURES = ['glm_10m']  # background model: regional GLM flashes in the last 10 minutes

FL = pd.read_csv(D / 'feature_list.csv')            # order matters for LightGBM's column sampling: keep it
F_ABI = FL.feature.tolist()
F_GLM = FL.feature[FL.in_glm_only_model].tolist()

T = pd.read_parquet(D / 'minutes.parquet')          # one row per minute (regional)
O = pd.read_parquet(D / 'objects.parquet')          # one row per (minute, storm object); trow = row in T


def run(mask_T, of, bf, use_offset):
    """Leave-one-storm-group-out on the minutes in mask_T; returns per-minute predictions (NaN outside mask_T)."""
    Tm = T[mask_T].reset_index(drop=True); rowmap = np.flatnonzero(mask_T)
    inv = np.full(len(T), -1); inv[rowmap] = np.arange(len(rowmap))
    Om = O[mask_T[O.trow]].reset_index(drop=True); Om['mrow'] = inv[Om.trow]; ym = Om.lma.to_numpy(float)
    po = np.zeros(len(Om)); pb = np.zeros(len(Tm))
    for g, tr, va in MET.logo_splits(Tm):
        itr = np.zeros(len(Tm), bool); itr[tr] = True; iva = np.zeros(len(Tm), bool); iva[va] = True
        otr, ova = itr[Om.mrow], iva[Om.mrow]
        if ova.any():
            k = ym[otr].sum() / Om.glm_1m[otr].sum()                       # LMA per GLM flash, training storms
            off = np.log(k * (Om.glm_2m.to_numpy() / 2 + EPS)); p = 0
            for s in SEEDS:
                m = lgb.LGBMRegressor(**GBM, random_state=s)
                if use_offset:
                    m.fit(Om.loc[otr, of], ym[otr], init_score=off[otr])
                    p = p + np.exp(m.predict(Om.loc[ova, of], raw_score=True) + off[ova])
                else:
                    m.fit(Om.loc[otr, of], ym[otr]); p = p + m.predict(Om.loc[ova, of])
            po[ova] = p / len(SEEDS)
        mb = lgb.LGBMRegressor(**BGP, random_state=0).fit(Tm.loc[tr, bf], Tm.lma_bg.iloc[tr])
        pb[va] = mb.predict(Tm.loc[va, bf])
    out = np.full(len(T), np.nan); out[rowmap] = np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + pb
    return out


def fit(mask, of):
    return (run(mask, of, BG_FEATURES, True) + run(mask, of, BG_FEATURES, False)) / 2


if __name__ == '__main__':
    t0 = time.time()
    has = T.abi_age_min.notna().to_numpy(); allm = np.ones(len(T), bool)
    glm_only = fit(allm, F_GLM)
    with_abi = fit(has, F_ABI)
    pred = np.where(has, with_abi, glm_only)
    (HERE / 'predictions').mkdir(exist_ok=True)
    pd.DataFrame({'time': T.time, 'pred': pred, 'has_abi': has}).to_parquet(HERE / 'predictions' / 'final_predictions.parquet')
    print(f'trained and predicted in {time.time() - t0:.0f}s')

    ok = has; Tk = T[ok].reset_index(drop=True)          # scores use minutes with an ABI scan, like every iteration
    r = MET.evaluate(Tk, pred[ok], 'final')
    st, wi = MET.storm_level_split(T, ok, pred)
    print(f"log error {r['logRMSE_10min_active']:.3f} (storm level {st:.3f} / within storm {wi:.3f}) | "
          f"R2 15 min {r['R2_15min']:.3f} | RMSE 15 min {r['RMSE_15min']:.0f} | rise corr {r['rise_corr_big']:.3f} | "
          f"storm totals median |log| {r['storm_total_abs_log_ratio_median']:.3f}")
    # baseline: LMA = k x GLM, one ratio from the training storms
    base = np.full(len(T), np.nan)
    for g, tr, va in MET.logo_splits(T):
        base[va] = T.lma.iloc[tr].sum() / T.glm.iloc[tr].sum() * T.glm.iloc[va].to_numpy()
    rb = MET.evaluate(Tk, base[ok], 'GLM x k')
    d, ci, f = MET.storm_bootstrap(Tk, base[ok], pred[ok])
    print(f"baseline GLM x k: log error {rb['logRMSE_10min_active']:.3f} | final - baseline {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    ref = HERE / 'predictions' / 'reference_predictions.parquet'
    # prediction-valid selection: blocks with >= 10 GLM flashes (known at prediction time)
    d = T.assign(p=pred, a=has.astype(int)); d['blk'] = np.arange(len(d)) // 10
    B = d.groupby('blk').agg(L=('lma', 'sum'), P=('p', 'sum'), G=('glm', 'sum'), a=('a', 'min'))
    b = B[(B.G >= 10) & (B.a == 1)]
    print(f"log error, blocks with >= 10 GLM flashes (prediction-valid): {np.mean(np.abs(np.log((b.P + 1) / (b.L + 1)))):.3f} "
          f"(n={len(b)}); headline above selects on LMA flashes and flatters the result")
    if ref.exists():
        rp = pd.read_parquet(ref).set_index('time').pred.reindex(T.time).to_numpy()
        print(f'max |difference| vs the reference predictions: {np.nanmax(np.abs(rp - pred)):.2e} flashes/min')

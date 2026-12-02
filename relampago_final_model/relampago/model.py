"""The final model: LightGBM Tweedie regressions on (minute, storm object) rows, summed to a regional rate per minute.

  offset model  starts from log(k x GLM rate of the last 2 min), k = LMA/GLM ratio of the training data, learns a
                multiplicative correction;   plain model: learns the count directly.   Prediction = their average.
  background    LMA flashes far from every GLM object (~1%), per minute, from the regional 10-min GLM count.
  ABI / no ABI  minutes with an ABI scan <= 20 min old use the 50-feature model, the others the 38-feature GLM-only one.

cross_validate(T, O)   leave-one-storm-group-out predictions (the thesis scores)
train(T, O)            fit on all rows -> a dict that save()/load() write/read (joblib)
predict(fitted, T, O)  per-minute LMA flashes for any tables built by tables.build (LMA not needed)
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import metrics as MET

GBM = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=300, num_leaves=15,
           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=-1, verbosity=-1)
BGP = dict(objective='tweedie', tweedie_variance_power=1.5, learning_rate=0.05, n_estimators=150, num_leaves=7,
           min_child_samples=300, n_jobs=-1, verbosity=-1)
EPS = 0.25                 # added to the 2-min GLM rate in the offset, so objects with 0 GLM flashes still get a value
SEED = 0
BG_FEATURES = ['glm_10m']
F_ABI = ['log_glm_1m', 'log_glm_2m', 'log_glm_10m', 'log_glm_10m_all', 'log_glm_10m_lag10', 'log_glm_10m_lag20', 'trend_5v5',
         'trend_10v10', 'age_min', 'log_peak_1m_sofar', 'log_glm_total_sofar', 'geo_area', 'mean_area', 'small_frac',
         'groups_pf', 'log_energy_pf', 'dur_pf', 'spread_km', 'min_dist', 'mean_dist', 'centroid_dist', 'in100_frac',
         'log_fed_max_5m', 'log_fed_pix_5m', 'log_fed_pix3_5m', 'log_fed_max_2m', 'log_minfa_5m', 'log_p10fa_5m',
         'log_minfa_2m', 'log_events_pf_5m', 'log_pix_pf_5m', 'log_toe_pf_5m', 'd_fed_max', 'd_minfa', 'd_toe', 'log_toe_5m',
         'fpx_max_wvir', 'fpx_ot2_px', 'fpx_ot2_frac', 'fpx_d0713', 'fpx_d1114', 'fpx_d1315', 'fpx_min_c08', 'fpx_d_max_wvir',
         'x_log_ot2_px', 'x_max_wvir', 'x_d0713', 'x_d1315', 'net_nst_1h', 'net_nst_day']   # order matters (column sampling)
ABI_ONLY = {'fpx_max_wvir', 'fpx_ot2_px', 'fpx_ot2_frac', 'fpx_d0713', 'fpx_d1114', 'fpx_d1315', 'fpx_min_c08',
            'fpx_d_max_wvir', 'x_log_ot2_px', 'x_max_wvir', 'x_d0713', 'x_d1315'}
F_GLM = [f for f in F_ABI if f not in ABI_ONLY]


def _offset(O, k):
    return np.log(k * (O.glm_2m.to_numpy() / 2 + EPS))


def _fit_pair(Otr, ytr, of, k):
    mo = lgb.LGBMRegressor(**GBM, random_state=SEED).fit(Otr[of], ytr, init_score=_offset(Otr, k))
    mp = lgb.LGBMRegressor(**GBM, random_state=SEED).fit(Otr[of], ytr)
    return mo, mp


def _pred_pair(mo, mp, O, of, k):
    return (np.exp(mo.predict(O[of], raw_score=True) + _offset(O, k)) + mp.predict(O[of])) / 2


def _run_cv(T, O, mask_T, of):
    """LOSO on the minutes in mask_T, exactly as the thesis code (offset and plain runs each with their own background)."""
    Tm = T[mask_T].reset_index(drop=True); rowmap = np.flatnonzero(mask_T)
    inv = np.full(len(T), -1); inv[rowmap] = np.arange(len(rowmap))
    Om = O[mask_T[O.trow]].reset_index(drop=True); Om['mrow'] = inv[Om.trow]; ym = Om.lma.to_numpy(float)
    res = []
    for use_offset in (True, False):
        po = np.zeros(len(Om)); pb = np.zeros(len(Tm))
        for g, tr, va in MET.logo_splits(Tm):
            itr = np.zeros(len(Tm), bool); itr[tr] = True; iva = np.zeros(len(Tm), bool); iva[va] = True
            otr, ova = itr[Om.mrow], iva[Om.mrow]
            if ova.any():
                k = ym[otr].sum() / Om.glm_1m[otr].sum()
                off = _offset(Om, k)
                m = lgb.LGBMRegressor(**GBM, random_state=SEED)
                if use_offset:
                    m.fit(Om.loc[otr, of], ym[otr], init_score=off[otr])
                    po[ova] = np.exp(m.predict(Om.loc[ova, of], raw_score=True) + off[ova])
                else:
                    m.fit(Om.loc[otr, of], ym[otr]); po[ova] = m.predict(Om.loc[ova, of])
            mb = lgb.LGBMRegressor(**BGP, random_state=0).fit(Tm.loc[tr, BG_FEATURES], Tm.lma_bg.iloc[tr])
            pb[va] = mb.predict(Tm.loc[va, BG_FEATURES])
        out = np.full(len(T), np.nan); out[rowmap] = np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + pb
        res.append(out)
    return (res[0] + res[1]) / 2


def cross_validate(T, O):
    has = T.abi_age_min.notna().to_numpy()
    glm_only = _run_cv(T, O, np.ones(len(T), bool), F_GLM)
    with_abi = _run_cv(T, O, has, F_ABI)
    return np.where(has, with_abi, glm_only)


def train(T, O):
    has = T.abi_age_min.notna().to_numpy()
    fitted = {'features_abi': F_ABI, 'features_glm': F_GLM}
    for name, mask, of in (('abi', has, F_ABI), ('glm', np.ones(len(T), bool), F_GLM)):
        Om = O[mask[O.trow]]; ym = Om.lma.to_numpy(float)
        k = ym.sum() / Om.glm_1m.sum()
        mo, mp = _fit_pair(Om, ym, of, k)
        Tm = T[mask]
        mb = lgb.LGBMRegressor(**BGP, random_state=0).fit(Tm[BG_FEATURES], Tm.lma_bg)
        fitted[name] = {'k': float(k), 'offset': mo, 'plain': mp, 'background': mb}
    return fitted


def predict(fitted, T, O):
    has = T.abi_age_min.notna().to_numpy()
    out = {}
    for name, of in (('abi', fitted['features_abi']), ('glm', fitted['features_glm'])):
        f = fitted[name]
        po = _pred_pair(f['offset'], f['plain'], O, of, f['k'])
        out[name] = np.bincount(O.trow, weights=po, minlength=len(T)) + f['background'].predict(T[BG_FEATURES])
    return np.where(has, out['abi'], out['glm']), has


def save(fitted, path):
    import joblib
    joblib.dump(fitted, path)


def load(path):
    import joblib
    return joblib.load(path)


def scores(T, pred, scan_times, label='model'):
    """The thesis scores on minutes with an ABI scan; needs LMA in T."""
    ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
    r = MET.evaluate(Tk, pred[ok], scan_times, label)
    st, wi = MET.storm_level_split(T, ok, pred)
    base = np.full(len(T), np.nan)
    for g, tr, va in MET.logo_splits(T):
        base[va] = T.lma.iloc[tr].sum() / T.glm.iloc[tr].sum() * T.glm.iloc[va].to_numpy()
    rb = MET.evaluate(Tk, base[ok], scan_times, 'GLM x k')
    d, ci, _ = MET.storm_bootstrap(Tk, base[ok], pred[ok])
    return (f"log error {r['logRMSE_10min_active']:.3f} (storm level {st:.3f} / within storm {wi:.3f}) | "
            f"R2 15 min {r['R2_15min']:.3f} | RMSE 15 min {r['RMSE_15min']:.0f} | rise corr {r['rise_corr_big']:.3f} | "
            f"storm totals median |log| {r['storm_total_abs_log_ratio_median']:.3f}\n"
            f"baseline GLM x k: log error {rb['logRMSE_10min_active']:.3f} | model - baseline {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")

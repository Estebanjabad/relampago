"""Feature contributions of it7 (the storm-object part of iteration 14), on minutes with ABI.

Refits the it7 ABI models (offset and no-offset variants, seed 0 only) leave-one-storm-out, keeps each fold's model, and
  1. SHAP (LightGBM TreeSHAP, pred_contrib) on the held-out storm: contributions to log(prediction); the offset variant's
     GLM-rate offset itself is not a feature (it is the starting point the model corrects).
  2. permutation importance: shuffle a feature (or group) inside each held-out storm, re-predict, and measure the change
     in 10-min logRMSE and 15-min RMSE of the regional sum (background model unchanged).

python -P models/explain_it7.py <tag>    -> models/preds/explain_it7_<tag>_{shap,perm}.csv
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = sys.argv[1]
sys.argv = [sys.argv[0], TAG]
sys.path.insert(0, str(ROOT / 'models'))
import it7_objects_l2 as M  # noqa: E402  (loads the cached tables and feature lists for TAG)
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R, T, O = M.R, M.T, M.O
GROUPS = {
    'GLM rate + history': ['log_glm_1m', 'log_glm_2m', 'log_glm_10m', 'log_glm_10m_all', 'log_glm_10m_lag10', 'log_glm_10m_lag20',
                           'trend_5v5', 'trend_10v10', 'age_min', 'log_peak_1m_sofar', 'log_glm_total_sofar'],
    'regional context': ['log_reg_glm_10m', 'share_of_region', 'n_obj'],
    'GLM flash size/energy': ['geo_area', 'mean_area', 'small_frac', 'groups_pf', 'log_energy_pf', 'dur_pf'],
    'GLM L2 detail (FED, min area, TOE)': M.L2F,
    'geometry (distance, spread)': ['spread_km', 'min_dist', 'mean_dist', 'centroid_dist', 'in100_frac'],
    'ABI C13 (footprint)': ['fp_min_tb', 'fp_mean_cell_min_tb', 'fp_cold50', 'fp_cold60', 'fp_cells_le_60', 'fp_d_min_tb', 'fp_d_cold60'],
    'time of day': ['solar_zenith'],
}
FEATS = M.OF_ABI
assert sorted(sum(GROUPS.values(), [])) == sorted(FEATS), set(FEATS) ^ set(sum(GROUPS.values(), []))
group_of = {f: g for g, fs in GROUPS.items() for f in fs}


def main():
    t0 = time.time()
    has = T.abi_age_min.notna().to_numpy()
    Tm = T[has].reset_index(drop=True); rowmap = np.flatnonzero(has)
    inv = np.full(len(T), -1); inv[rowmap] = np.arange(len(rowmap))
    Om = O[has[O.trow]].reset_index(drop=True); Om['mrow'] = inv[Om.trow]; ym = Om.lma.to_numpy(float)
    Xo = Om[FEATS]
    folds = []   # (ova index, off, model_offset, model_plain), background prediction per minute
    pb = np.zeros(len(Tm))
    for g, tr, va in R.logo_splits(Tm):
        itr = np.zeros(len(Tm), bool); itr[tr] = True; iva = np.zeros(len(Tm), bool); iva[va] = True
        otr, ova = itr[Om.mrow], iva[Om.mrow]
        pb[va] = lgb.LGBMRegressor(**M.BGP, random_state=0).fit(Tm.loc[tr, M.BF_ABI], Tm.lma_bg.iloc[tr]).predict(Tm.loc[va, M.BF_ABI])
        if not ova.any():
            continue
        k = ym[otr].sum() / Om.glm_1m[otr].sum(); off = np.log(k * (Om.glm_2m.to_numpy() / 2 + M.EPS))
        m1 = lgb.LGBMRegressor(**M.GBM, random_state=0).fit(Xo[otr], ym[otr], init_score=off[otr])
        m2 = lgb.LGBMRegressor(**M.GBM, random_state=0).fit(Xo[otr], ym[otr])
        folds.append((np.flatnonzero(ova), off, m1, m2))
    print(f'refit {len(folds)} folds x 2 variants ({time.time() - t0:.0f}s)', flush=True)

    def predict(X):
        po = np.zeros(len(Om))
        for idx, off, m1, m2 in folds:
            xv = X.iloc[idx]
            po[idx] = (np.exp(m1.predict(xv, raw_score=True) + off[idx]) + m2.predict(xv)) / 2
        return np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + pb, po

    base_min, base_obj = predict(Xo)
    stored = pd.read_parquet(ROOT / 'models' / 'preds' / f'it7_{TAG}.parquet').abi_avg.to_numpy()[has]
    print(f'check vs stored it7 (3 seeds): corr {np.corrcoef(base_min, stored)[0, 1]:.4f}, sum ratio {base_min.sum() / stored.sum():.3f}')
    ev = lambda p: R.evaluate(Tm, p)
    b = ev(base_min)

    # 1. SHAP on held-out rows, both variants averaged (log scale)
    shap = np.zeros((len(Om), len(FEATS)))
    for idx, off, m1, m2 in folds:
        xv = Xo.iloc[idx]
        shap[idx] = (m1.predict(xv, pred_contrib=True)[:, :-1] + m2.predict(xv, pred_contrib=True)[:, :-1]) / 2
    w = base_obj / base_obj.sum()                        # weight object-minutes by predicted flashes
    act = Om.lma.to_numpy() >= 1
    S = pd.DataFrame({'feature': FEATS, 'group': [group_of[f] for f in FEATS],
                      'mean_abs_shap': np.abs(shap).mean(0),
                      'flash_weighted_abs_shap': (np.abs(shap) * w[:, None]).sum(0),
                      'abs_shap_active': np.abs(shap[act]).mean(0)})
    big = Om.cv_group.isin(['2019-02-22', '2018-12-20', '2019-01-25', '2018-12-13', '2019-02-08']).to_numpy()
    for g in ['2019-02-22', '2018-12-20', '2019-02-08']:
        sel = (Om.cv_group == g).to_numpy()
        ww = base_obj[sel] / base_obj[sel].sum()
        S[f'signed_shap_{g}'] = (shap[sel] * ww[:, None]).sum(0)      # >0: this feature raised this storm's prediction
    S = S.sort_values('flash_weighted_abs_shap', ascending=False)
    S.to_csv(ROOT / 'models' / 'preds' / f'explain_it7_{TAG}_shap.csv', index=False)
    G = S.groupby('group')[['flash_weighted_abs_shap']].sum().sort_values('flash_weighted_abs_shap', ascending=False)
    G['share_%'] = 100 * G.flash_weighted_abs_shap / G.flash_weighted_abs_shap.sum()
    pd.set_option('display.width', 220)
    print('\nSHAP by group (flash-weighted mean |contribution to log prediction|):'); print(G.round(3).to_string())
    print('\nTop 20 features:'); print(S.head(20).drop(columns=['abs_shap_active']).round(3).to_string(index=False))

    # 2. permutation importance (groups, then the top 15 single features); shuffle within each held-out storm
    rng = np.random.default_rng(0)
    rows = []
    targets = [(g, fs) for g, fs in GROUPS.items()] + [(f, [f]) for f in S.feature.head(15)]
    for name, fs in targets:
        d_log, d_rmse = [], []
        for rep in range(3):
            X = Xo.copy()
            for idx, *_ in folds:
                perm = rng.permutation(idx)
                X.iloc[idx, [FEATS.index(f) for f in fs]] = Xo.iloc[perm][fs].to_numpy()
            r = ev(predict(X)[0])
            d_log.append(r['logRMSE_10min_active'] - b['logRMSE_10min_active']); d_rmse.append(r['RMSE_15min'] - b['RMSE_15min'])
        rows.append({'shuffled': name, 'kind': 'group' if name in GROUPS else 'feature', 'n_feats': len(fs),
                     'logRMSE_increase': np.mean(d_log), 'RMSE15_increase': np.mean(d_rmse)})
        print(f'  shuffled {name:38s} logRMSE +{np.mean(d_log):.3f}  RMSE15 {np.mean(d_rmse):+.0f}', flush=True)
    P = pd.DataFrame(rows); P.to_csv(ROOT / 'models' / 'preds' / f'explain_it7_{TAG}_perm.csv', index=False)
    print(f'\nbaseline (this refit): logRMSE {b["logRMSE_10min_active"]:.3f}, RMSE15 {b["RMSE_15min"]:.0f} | {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

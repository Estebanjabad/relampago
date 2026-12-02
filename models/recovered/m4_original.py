import sys, time, warnings
sys.path.insert(0, '/home/ejabad'); sys.path.insert(0, '/home/ejabad/storm_viewer')
import numpy as np, pandas as pd, lightgbm as lgb
import relampago_lib as R, relampago_objects as RO
warnings.filterwarnings('ignore')
S = '/tmp/claude-11239/-home-ejabad/84c06a6d-16e0-4c4f-82e9-bd7469acdef0/scratchpad'
t0 = time.time()
T = R.build_minute_table().reset_index(drop=True)
glm, lma, O = RO.build_objects(T); O = RO.add_object_features(O, T)
T.to_parquet(f'{S}/minute_table_filled.parquet'); O.to_parquet(f'{S}/objects_filled.parquet'); lma[['time', 'obj', 'obj_dist_km']].to_parquet(f'{S}/lma_obj_filled.parquet')
old = pd.read_parquet(f'{S}/minute_table.parquet')
print(f'tables {time.time() - t0:.0f}s | minutes {len(T)} | with ABI: before {old.abi_age_min.notna().sum()} now {T.abi_age_min.notna().sum()}', flush=True)
T['abi_min_tb'] = T.abi_min_tb.clip(lower=-90)
tns = T.time.astype('int64').to_numpy(); row_of = pd.Series(np.arange(len(T)), index=tns)
O = O[O.time_ns.isin(tns)].reset_index(drop=True); O['trow'] = row_of.reindex(O.time_ns).to_numpy()
bg = (lma[lma.obj == -2].time.astype('int64') // 60_000_000_000 * 60_000_000_000).value_counts()
T['lma_bg'] = bg.reindex(tns).fillna(0).to_numpy()
for c in ['glm_1m', 'glm_2m', 'glm_10m', 'glm_10m_all', 'glm_10m_lag10', 'glm_10m_lag20', 'peak_1m_sofar', 'glm_total_sofar', 'reg_glm_10m']:
    O['log_' + c] = np.log1p(O[c])
O['log_energy_pf'] = np.log(O.energy_pf)
OF_GLM = ['log_glm_1m', 'log_glm_2m', 'log_glm_10m', 'log_glm_10m_all', 'log_glm_10m_lag10', 'log_glm_10m_lag20', 'trend_5v5',
          'trend_10v10', 'age_min', 'log_peak_1m_sofar', 'log_glm_total_sofar', 'geo_area', 'mean_area', 'small_frac', 'groups_pf',
          'log_energy_pf', 'dur_pf', 'spread_km', 'min_dist', 'mean_dist', 'centroid_dist', 'in100_frac', 'n_obj',
          'log_reg_glm_10m', 'share_of_region', 'solar_zenith']
OF_ABI = OF_GLM[:-1] + ['fp_min_tb', 'fp_mean_cell_min_tb', 'fp_cold50', 'fp_cold60', 'fp_cells_le_60', 'fp_d_min_tb', 'fp_d_cold60', 'solar_zenith']
BF_ABI = ['abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'd_abi_min_tb', 'glm_30m', 'glm_10m', 'solar_zenith', 'abi_age_min']
BF_GLM = ['glm_30m', 'glm_10m', 'solar_zenith']
GBM = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=300, num_leaves=15,
           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=16, verbosity=-1)
BGP = dict(objective='tweedie', tweedie_variance_power=1.5, learning_rate=0.05, n_estimators=150, num_leaves=7,
           min_child_samples=300, n_jobs=16, verbosity=-1)
y = O.lma.to_numpy(float); EPS = 0.25

def run(mask_T, of, bf, use_offset, seeds=(0, 1, 2)):
    """Train/predict on minutes in mask_T only (LOSO CV); returns per-minute predictions (NaN outside mask)."""
    Tm = T[mask_T].reset_index(drop=True); rowmap = np.flatnonzero(mask_T)
    inv = np.full(len(T), -1); inv[rowmap] = np.arange(len(rowmap))
    Om = O[mask_T[O.trow]].reset_index(drop=True); Om['mrow'] = inv[Om.trow]; ym = Om.lma.to_numpy(float)
    po = np.zeros(len(Om)); pb = np.zeros(len(Tm))
    for g, tr, va in R.logo_splits(Tm):
        itr = np.zeros(len(Tm), bool); itr[tr] = True; iva = np.zeros(len(Tm), bool); iva[va] = True
        otr, ova = itr[Om.mrow], iva[Om.mrow]
        if ova.any():
            k = ym[otr].sum() / Om.glm_1m[otr].sum(); off = np.log(k * (Om.glm_2m.to_numpy() / 2 + EPS)); p = 0
            for s in seeds:
                m = lgb.LGBMRegressor(**GBM, random_state=s)
                if use_offset:
                    m.fit(Om.loc[otr, of], ym[otr], init_score=off[otr]); p = p + np.exp(m.predict(Om.loc[ova, of], raw_score=True) + off[ova])
                else:
                    m.fit(Om.loc[otr, of], ym[otr]); p = p + m.predict(Om.loc[ova, of])
            po[ova] = p / len(seeds)
        pb[va] = lgb.LGBMRegressor(**BGP, random_state=0).fit(Tm.loc[tr, bf], Tm.lma_bg.iloc[tr]).predict(Tm.loc[va, bf])
    out = np.full(len(T), np.nan); out[rowmap] = np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + pb
    return out

has = T.abi_age_min.notna().to_numpy(); allm = np.ones(len(T), bool)
t = time.time(); abi_avg = (run(has, OF_ABI, BF_ABI, True) + run(has, OF_ABI, BF_ABI, False)) / 2; print(f'ABI models {time.time() - t:.0f}s', flush=True)
t = time.time(); glm_avg = (run(allm, OF_GLM, BF_GLM, True) + run(allm, OF_GLM, BF_GLM, False)) / 2; print(f'GLM-only models {time.time() - t:.0f}s', flush=True)
comb = np.where(has, abi_avg, glm_avg)
pd.DataFrame({'time': T.time, 'abi_avg': abi_avg, 'glm_avg': glm_avg, 'combined': comb, 'has_abi': has}).to_parquet(f'{S}/m4_preds.parquet')
# comparisons
it4 = pd.read_parquet('/home/ejabad/storm_viewer/iterations/it4_objects_avg_fallback.parquet').set_index('time').pred
p4 = it4.reindex(T.time).to_numpy()
oldabi = T.time.isin(old.time[old.abi_age_min.notna()]).to_numpy()
newabi = has & ~oldabi
pd.set_option('display.width', 250)
rows = []
for lab, msk in [('old ABI minutes', oldabi), ('newly filled minutes', newabi), ('all minutes', allm), ('minutes still without ABI', ~has)]:
    if msk.sum() < 100: continue
    Ts = T[msk].reset_index(drop=True)
    for name, p in [('it4 (old ABI + fallback)', p4), ('it5 (filled ABI + fallback)', comb), ('GLM-only everywhere', glm_avg)]:
        try:
            r = R.evaluate(Ts, p[msk], f'{lab} | {name}')
        except ZeroDivisionError:
            r = {'model': f'{lab} | {name}'}
        rows.append(r)
print(pd.DataFrame(rows).set_index('model')[['logRMSE_10min_active', 'storm_total_abs_log_ratio_median', 'rise_corr_big', 'rise_captured_median', 'RMSE_15min', 'R2_15min', 'sum_ratio']].round(3).to_string())
for lab, msk in [('newly filled minutes', newabi), ('all minutes', allm)]:
    Ts = T[msk].reset_index(drop=True)
    m, ci, f = R.storm_bootstrap(Ts, p4[msk], comb[msk]); print(f'{lab}: it5 - it4 logRMSE {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f*100:.0f}% better)')

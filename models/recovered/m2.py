import sys, time, warnings
sys.path.insert(0, '/home/ejabad')
import numpy as np, pandas as pd, lightgbm as lgb
import relampago_lib as R
warnings.filterwarnings('ignore')
S = '/tmp/claude-11239/-home-ejabad/84c06a6d-16e0-4c4f-82e9-bd7469acdef0/scratchpad'
T = pd.read_parquet(f'{S}/minute_table.parquet')
T = T[T.abi_age_min.notna()].reset_index(drop=True)
T['abi_min_tb'] = T.abi_min_tb.clip(lower=-90)
O = pd.read_parquet(f'{S}/objects.parquet')
lma = pd.read_parquet(f'{S}/lma_obj.parquet')
tns = T.time.astype('int64').to_numpy(); row_of = pd.Series(np.arange(len(T)), index=tns)
O = O[O.time_ns.isin(tns)].reset_index(drop=True)
O['trow'] = row_of.reindex(O.time_ns).to_numpy()
# background target per minute
bg = lma[lma.obj == -2].time.astype('int64') // R.MIN * R.MIN if hasattr(R, 'MIN') else None
bg = (lma[lma.obj == -2].time.astype('int64') // 60_000_000_000 * 60_000_000_000).value_counts()
T['lma_bg'] = bg.reindex(tns).fillna(0).to_numpy()
y_obj = O.lma.to_numpy(float)
chk = np.bincount(O.trow, weights=y_obj, minlength=len(T)) + T.lma_bg.to_numpy()
print(f'object rows {len(O)} | LMA in objects+background {chk.sum():.0f} vs regional {T.lma.sum()} ({chk.sum()/T.lma.sum():.4f})', flush=True)

for c in ['glm_1m', 'glm_2m', 'glm_10m', 'glm_10m_all', 'glm_10m_lag10', 'glm_10m_lag20', 'peak_1m_sofar', 'glm_total_sofar', 'reg_glm_10m']:
    O['log_' + c] = np.log1p(O[c])
O['log_energy_pf'] = np.log(O.energy_pf)
OF = ['log_glm_1m', 'log_glm_2m', 'log_glm_10m', 'log_glm_10m_all', 'log_glm_10m_lag10', 'log_glm_10m_lag20', 'trend_5v5',
      'trend_10v10', 'age_min', 'log_peak_1m_sofar', 'log_glm_total_sofar', 'geo_area', 'mean_area', 'small_frac', 'groups_pf',
      'log_energy_pf', 'dur_pf', 'spread_km', 'min_dist', 'mean_dist', 'centroid_dist', 'in100_frac', 'n_obj',
      'log_reg_glm_10m', 'share_of_region', 'fp_min_tb', 'fp_mean_cell_min_tb', 'fp_cold50', 'fp_cold60', 'fp_cells_le_60',
      'fp_d_min_tb', 'fp_d_cold60', 'solar_zenith']
BF = ['abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'd_abi_min_tb', 'glm_30m', 'glm_10m', 'solar_zenith', 'abi_age_min']
EPS = 0.25
GBM = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=300, num_leaves=15,
           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=16, verbosity=-1)
STRONG = {**GBM, 'num_leaves': 7, 'min_child_samples': 500, 'n_estimators': 200}
BGP = dict(objective='tweedie', tweedie_variance_power=1.5, learning_rate=0.05, n_estimators=150, num_leaves=7,
           min_child_samples=300, n_jobs=16, verbosity=-1)

def run(params, use_offset=True, seeds=(0, 1, 2), feats=OF):
    pred_obj = np.zeros(len(O)); pred_bg = np.zeros(len(T))
    for g, tr, va in R.logo_splits(T):
        itr = np.zeros(len(T), bool); itr[tr] = True; iva = np.zeros(len(T), bool); iva[va] = True
        otr, ova = itr[O.trow], iva[O.trow]
        k = y_obj[otr].sum() / O.glm_1m[otr].sum()
        off = np.log(k * (O.glm_2m.to_numpy() / 2 + EPS))
        p = 0
        for s in seeds:
            m = lgb.LGBMRegressor(**params, random_state=s)
            if use_offset:
                m.fit(O.loc[otr, feats], y_obj[otr], init_score=off[otr])
                p = p + np.exp(m.predict(O.loc[ova, feats], raw_score=True) + off[ova])
            else:
                m.fit(O.loc[otr, feats], y_obj[otr]); p = p + m.predict(O.loc[ova, feats])
        pred_obj[ova] = p / len(seeds)
        mb = lgb.LGBMRegressor(**BGP, random_state=0).fit(T.loc[tr, BF], T.lma_bg.iloc[tr])
        pred_bg[va] = mb.predict(T.loc[va, BF])
    return pred_obj, pred_bg, np.bincount(O.trow, weights=pred_obj, minlength=len(T)) + pred_bg

prev = pd.read_parquet(f'{S}/m1_preds.parquet')
assert (prev.time.values == T.time.values).all()
P, rows = {'Regional: LightGBM + GLM offset': prev['LightGBM + GLM offset'].to_numpy(),
           'Regional: LightGBM, no offset': prev['LightGBM, no offset'].to_numpy()}, []
for name, (params, off) in {'Objects: LightGBM + GLM offset': (GBM, True),
                            'Objects: LightGBM + GLM offset, strong reg.': (STRONG, True),
                            'Objects: LightGBM, no offset': (GBM, False)}.items():
    t = time.time(); po, pb, P[name] = run(params, off)
    if name == 'Objects: LightGBM + GLM offset':
        O['pred'] = po; O[['time_ns', 'obj', 'cv_group', 'lma', 'glm_1m', 'pred']].to_parquet(f'{S}/m2_object_preds.parquet')
        print(f'background share of predicted total: {pb.sum() / P[name].sum():.3%}')
    print(f'{name}: {time.time() - t:.0f}s', flush=True)
for name, p in P.items():
    rows.append(R.evaluate(T, p, name))
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).set_index('model').round(3).to_string())
for a, b in [('Regional: LightGBM + GLM offset', 'Objects: LightGBM + GLM offset'),
             ('Regional: LightGBM, no offset', 'Objects: LightGBM + GLM offset'),
             ('Objects: LightGBM, no offset', 'Objects: LightGBM + GLM offset'),
             ('Objects: LightGBM + GLM offset', 'Objects: LightGBM + GLM offset, strong reg.')]:
    m, ci, frac = R.storm_bootstrap(T, P[a], P[b])
    print(f'logRMSE {b} - {a}: {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] ({frac*100:.0f}% of resamples better)')
pd.DataFrame(P).assign(time=T.time, lma=T.lma, cv_group=T.cv_group).to_parquet(f'{S}/m2_preds.parquet')
g = pd.DataFrame(P).assign(lma=T.lma, cv_group=T.cv_group).groupby('cv_group').sum()
g = g[g.lma > 20000].sort_values('lma', ascending=False)
print('\nper-storm pred/obs:'); print(g.drop(columns='lma').div(g.lma, axis=0).round(2).assign(lma=g.lma).to_string())

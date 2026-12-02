import sys, time, warnings
sys.path.insert(0, '/home/ejabad')
import numpy as np, pandas as pd, lightgbm as lgb
import statsmodels.api as sm
import relampago_lib as R
warnings.filterwarnings('ignore')
S = '/tmp/claude-11239/-home-ejabad/84c06a6d-16e0-4c4f-82e9-bd7469acdef0/scratchpad'
T = pd.read_parquet(f'{S}/minute_table.parquet')
T = T[T.abi_age_min.notna()].reset_index(drop=True)
T['abi_min_tb'] = T.abi_min_tb.clip(lower=-90); T['abi_min_tb_at_glm'] = T.abi_min_tb_at_glm.clip(lower=-90)
T['log_energy_pf'] = np.log(T.glm_energy_per_flash_10m)
for w in (2, 5, 10, 30):
    T[f'log_glm_{w}m'] = np.log1p(T[f'glm_{w}m'])
T['glm_rate2'] = T.glm_2m / 2
SPLITS = list(R.logo_splits(T))
y = T.lma.to_numpy(float)
print('minutes', len(T), 'groups', T.cv_group.nunique(), flush=True)

FEATS = ['log_glm_2m', 'log_glm_5m', 'log_glm_10m', 'log_glm_30m', 'glm_trend10', 'glm_geo_area_10m', 'glm_mean_area_10m',
         'glm_small_frac_10m', 'glm_groups_per_flash_10m', 'log_energy_pf', 'glm_dur_per_flash_10m', 'glm_cells_10m_max',
         'glm_conc_10m', 'glm_peak_30m', 'glm_mean_dist', 'abi_min_tb', 'abi_cold40_frac', 'abi_cold50_frac', 'abi_cold60_frac',
         'abi_mean_tb', 'abi_cells_min_le_60', 'abi_cells_min_le_70', 'd_abi_min_tb', 'd_abi_cold50_frac', 'd_abi_cold60_frac',
         'd_abi_cells_min_le_60', 'abi_tb_at_glm', 'abi_min_tb_at_glm', 'abi_age_min', 'solar_zenith']

def cv(fit_predict):
    p = np.zeros(len(T))
    for g, tr, va in SPLITS:
        p[va] = fit_predict(tr, va)
    return p

# --- baselines
def glm_k(tr, va):
    k = y[tr].sum() / T.glm.iloc[tr].sum(); return k * T.glm_rate2.iloc[va].to_numpy()
cls = pd.qcut(T.glm_geo_area_10m.fillna(-1), 6, labels=False, duplicates='drop').to_numpy()
def glm_k_class(tr, va):
    d = pd.DataFrame({'c': cls[tr], 'y': y[tr], 'g': T.glm.iloc[tr].to_numpy()}).groupby('c').sum()
    k = (d.y / d.g.clip(lower=1)).reindex(range(cls.max() + 1)).fillna(y[tr].sum() / T.glm.iloc[tr].sum())
    return k.to_numpy()[cls[va]] * T.glm_rate2.iloc[va].to_numpy()

# --- offset
EPS = 0.25
def offset(tr, idx):
    k = y[tr].sum() / T.glm.iloc[tr].sum()
    return np.log(k * (T.glm_rate2.iloc[idx].to_numpy() + EPS))

def gbm(params, use_offset, seeds=(0, 1, 2)):
    def f(tr, va):
        X = T[FEATS]; out = 0
        for s in seeds:
            m = lgb.LGBMRegressor(**params, random_state=s)
            if use_offset:
                m.fit(X.iloc[tr], y[tr], init_score=offset(tr, tr))
                out = out + np.exp(m.predict(X.iloc[va], raw_score=True) + offset(tr, va))
            else:
                m.fit(X.iloc[tr], y[tr]); out = out + m.predict(X.iloc[va])
        return out / len(seeds)
    return f

BASE = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=300, num_leaves=15,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10,
            n_jobs=16, verbosity=-1)
STRONG = {**BASE, 'num_leaves': 7, 'min_child_samples': 500, 'n_estimators': 200}

# --- spline GLM with offset (Tweedie, log link), a few physically motivated smooth terms
from patsy import dmatrix
GAM_TERMS = ['log_glm_10m', 'glm_geo_area_10m', 'glm_groups_per_flash_10m', 'glm_trend10', 'abi_tb_at_glm', 'abi_cold60_frac',
             'solar_zenith', 'glm_mean_dist']
def gam(tr, va):
    D = T[GAM_TERMS].copy()
    for c in GAM_TERMS:
        med = D[c].iloc[tr].median(); D[c + '_na'] = D[c].isna().astype(float); D[c] = D[c].fillna(med)
    D['glm_geo_area_10m'] = np.log(D.glm_geo_area_10m)
    lo, hi = D.iloc[tr].quantile(0.005), D.iloc[tr].quantile(0.995)
    D[GAM_TERMS] = D[GAM_TERMS].clip(lo[GAM_TERMS], hi[GAM_TERMS], axis=1)
    form = ' + '.join(f'cr({c}, df=4)' for c in GAM_TERMS) + ' + ' + ' + '.join(c + '_na' for c in GAM_TERMS if D[c + '_na'].any())
    Xtr = dmatrix(form, D.iloc[tr], return_type='dataframe')
    Xva = dmatrix(Xtr.design_info, D.iloc[va], return_type='dataframe')
    m = sm.GLM(y[tr], Xtr, family=sm.families.Tweedie(var_power=1.3), offset=offset(tr, tr)).fit_regularized(alpha=1e-4, L1_wt=0.0, maxiter=200)
    return np.exp(np.clip(Xva.to_numpy() @ m.params.to_numpy() + offset(tr, va), -20, 12))

MODELS = {'GLM x k': glm_k, 'GLM x k(flash-size class)': glm_k_class,
          'LightGBM, no offset': gbm(BASE, False), 'LightGBM + GLM offset': gbm(BASE, True),
          'LightGBM + GLM offset, strong reg.': gbm(STRONG, True), 'Spline GLM + GLM offset': gam}
P, rows = {}, []
for name, f in MODELS.items():
    t = time.time(); P[name] = cv(f)
    rows.append(R.evaluate(T, P[name], name)); print(f'{name}: {time.time() - t:.0f}s', flush=True)
res = pd.DataFrame(rows).set_index('model')
pd.set_option('display.width', 250)
print(res.round(3).to_string())
for a, b in [('GLM x k', 'LightGBM + GLM offset'), ('LightGBM, no offset', 'LightGBM + GLM offset'),
             ('LightGBM, no offset', 'Spline GLM + GLM offset'), ('LightGBM + GLM offset', 'LightGBM + GLM offset, strong reg.')]:
    m, ci, frac = R.storm_bootstrap(T, P[a], P[b])
    print(f'logRMSE {b} - {a}: {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  ({frac*100:.0f}% of resamples better)')
pd.DataFrame(P).assign(time=T.time, lma=T.lma, cv_group=T.cv_group).to_parquet(f'{S}/m1_preds.parquet')

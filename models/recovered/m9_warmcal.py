"""Iteration 9: warm-top calibration of iteration 8, learned leave-one-storm-out.
Per minute: GLM-weighted ABI cloud-top temperature of the storm objects (10-min smoothed). Bin it; per bin a
factor = (LMA + k) / (pred + k) learned on the OTHER storm groups only; multiply the held-out group's prediction.
Minutes without ABI keep factor 1."""
import sys
sys.path.insert(0, '/home/ejabad')
import numpy as np, pandas as pd
import relampago_lib as R

S = '/tmp/claude-11239/-home-ejabad/84c06a6d-16e0-4c4f-82e9-bd7469acdef0/scratchpad'
T = pd.read_parquet(f'{S}/minute_table_filled.parquet').reset_index(drop=True)
P8 = pd.read_parquet('/home/ejabad/storm_viewer/iterations/it8_l2_blend25.parquet').set_index('time').pred.reindex(T.time).to_numpy()
O = pd.read_parquet(f'{S}/objects_filled.parquet')
O = O[O.fp_min_tb.notna()].copy()
O['w'] = O.glm_10m.clip(lower=0.1)
O['wt'] = O.w * O.fp_min_tb
tb = O.groupby('time').wt.sum() / O.groupby('time').w.sum()
tb = tb.reindex(T.time).to_numpy()
tb_s = pd.Series(tb).rolling(10, min_periods=1).mean().to_numpy()
EDGES = [-200, -70, -65, -60, -55, -45, 100]
K = float(sys.argv[1]) if len(sys.argv) > 1 else 2000.0
b = np.digitize(tb_s, EDGES[1:-1])
has = np.isfinite(tb_s)
y = T.lma.to_numpy()
out = P8.copy()
fac_table = []
for tr, va in R.logo_splits(T):
    f = np.ones(len(EDGES) - 1)
    for k in range(len(f)):
        m = has[tr] & (b[tr] == k)
        f[k] = (y[tr][m].sum() + K) / (P8[tr][m].sum() + K)
    f = np.clip(f, 0.7, 1.6)
    fac_table.append(f)
    v = va[has[va]]
    out[v] = P8[v] * f[b[v]]
F = np.array(fac_table)
print('factor per bin (mean over folds, min-max):')
for k in range(len(EDGES) - 1):
    print(f'  tb {EDGES[k]:>5} to {EDGES[k+1]:>4}: {F[:, k].mean():.3f} [{F[:, k].min():.3f}, {F[:, k].max():.3f}]')
ok = np.isfinite(T.abi_age_min.to_numpy())
E = pd.DataFrame([R.evaluate(T[ok], P8[ok], '8'), R.evaluate(T[ok], out[ok], '9 warm-cal')]).set_index('model')
pd.set_option('display.width', 250)
print(E[['logRMSE_10min_active', 'storm_total_abs_log_ratio_median', 'rise_corr_big', 'rise_captured_median', 'RMSE_15min', 'RMSE_15min_no_0125', 'R2_15min']].round(3))
d = R.storm_bootstrap(T[ok], P8[ok], out[ok])
print('bootstrap 9-8 logRMSE', d)
for g in ['2018-12-20', '2019-03-14', '2019-03-16', '2019-02-22', '2019-02-08', '2018-12-26', '2019-01-25']:
    m = (T.cv_group == g).to_numpy()
    print(f'  {g}: storm total model/LMA  8: {P8[m].sum() / y[m].sum():.2f}   9: {out[m].sum() / y[m].sum():.2f}')
pd.DataFrame({'time': T.time, 'pred': out}).to_parquet(f'{S}/m9_preds.parquet')

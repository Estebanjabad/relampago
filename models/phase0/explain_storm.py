"""Why does it7 (net + extra ABI, tag drop) under-predict a storm? SHAP of the offset model on one held-out storm block.

The offset model starts from k_global * GLM (k = training LMA/GLM) and its trees correct log(k). So the SHAP values
of a block are the log-adjustments of k per feature; their sum + the tree bias is the model's log(k / k_global).
Compare with the truth log(k_true / k_global).

RELAMPAGO_NETWORK=1 RELAMPAGO_EXTRA_ABI=1 python -P models/phase0/explain_storm.py drop 2019-01-08 '2019-01-08 16:30' '2019-01-08 19:30'
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAG, GROUP, A, B = sys.argv[1:5]
sys.argv = [sys.argv[0], TAG]
sys.path.insert(0, str(ROOT / 'models'))
import it7_objects_l2 as M  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T, O = M.T, M.O
FE = M.OF_ABI
GROUPS = [('GLM rate/history', ['log_glm_1m', 'log_glm_2m', 'log_glm_10m', 'log_glm_10m_all', 'log_glm_10m_lag10', 'log_glm_10m_lag20',
                                'trend_5v5', 'trend_10v10', 'age_min', 'log_peak_1m_sofar', 'log_glm_total_sofar']),
          ('GLM flash size/energy', ['geo_area', 'mean_area', 'small_frac', 'groups_pf', 'log_energy_pf', 'dur_pf']),
          ('GLM L2 detail', M.L2F),
          ('geometry (distance)', ['spread_km', 'min_dist', 'mean_dist', 'centroid_dist', 'in100_frac']),
          ('regional context', ['log_reg_glm_10m', 'share_of_region', 'n_obj']),
          ('ABI C13', ['fp_min_tb', 'fp_mean_cell_min_tb', 'fp_cold50', 'fp_cold60', 'fp_cells_le_60', 'fp_d_min_tb', 'fp_d_cold60']),
          ('extra ABI channels', [f for f in FE if f.startswith(('fpx_', 'x_'))]),
          ('LMA network', [f for f in FE if f.startswith('net_')]),
          ('time of day', ['solar_zenith'])]
gof = {f: g for g, fs in GROUPS for f in fs}
assert set(gof) == set(FE), set(FE) ^ set(gof)

has = T.abi_age_min.notna().to_numpy()
Om = O[has[O.trow]].reset_index(drop=True)
Om['time'] = pd.to_datetime(T.time.to_numpy()[Om.trow], utc=True)
y = Om.lma.to_numpy(float)
tr = (Om.cv_group != GROUP).to_numpy()
blk = (~tr) & (Om.time >= pd.Timestamp(A, tz='UTC')).to_numpy() & (Om.time < pd.Timestamp(B, tz='UTC')).to_numpy()
k = y[tr].sum() / Om.glm_1m[tr].sum()
off = np.log(k * (Om.glm_2m.to_numpy() / 2 + M.EPS))
m = lgb.LGBMRegressor(**M.GBM, random_state=0).fit(Om.loc[tr, FE], y[tr], init_score=off[tr])
X = Om.loc[blk, FE]
raw = m.predict(X, raw_score=True)
pred = np.exp(raw + off[blk])
sh = m.predict(X, pred_contrib=True)
w = pred / pred.sum()
glm2 = (Om.glm_2m[blk] / 2).sum()
print(f'block {A} -> {B}: {blk.sum()} object-minutes, LMA {y[blk].sum():.0f}, GLM(2-min mean) {glm2:.0f}, pred {pred.sum():.0f}')
print(f'k_global (training LMA/GLM) {k:.2f}; truth k {y[blk].sum() / glm2:.2f}; model k {pred.sum() / glm2:.2f}')
print(f'log(model k / k_global) = {np.log(pred.sum() / glm2 / k):+.2f}   log(truth k / k_global) = {np.log(y[blk].sum() / glm2 / k):+.2f}')
S = pd.DataFrame({'feature': FE, 'group': [gof[f] for f in FE], 'shap': (sh[:, :-1] * w[:, None]).sum(0),
                  'value_block': X.mean().to_numpy(), 'value_train_median': Om.loc[tr, FE].median().to_numpy()})
print(f"tree bias {(sh[:, -1] * w).sum():+.2f}")
print('\nlog-adjustment of k by group (prediction-weighted; <0 pulls the prediction down):')
print(S.groupby('group').shap.sum().sort_values().round(3).to_string())
print('\ntop features:')
print(S.reindex(S.shap.abs().sort_values(ascending=False).index).head(12).round(3).to_string(index=False))

# ---- relative to comparable active minutes of the training storms (similar 10-min GLM rate) ---------------------------
lo, hi = np.quantile(Om.log_glm_10m[blk], [0.1, 0.9])
ref = tr & (Om.log_glm_10m.to_numpy() >= lo) & (Om.log_glm_10m.to_numpy() <= hi)
Xr = Om.loc[ref, FE]
shr = m.predict(Xr, pred_contrib=True)[:, :-1]
# unweighted mean SHAP per object-minute (log scale) -> difference = why this block's log(k) differs from the reference
d = sh[:, :-1].mean(0) - shr.mean(0)
lk = lambda idx, p: np.log(p / (Om.glm_2m[idx].to_numpy() / 2 + M.EPS))
pr = np.exp(m.predict(Xr, raw_score=True) + off[ref])
print(f'\nreference: {ref.sum()} active object-minutes of other storms with log_glm_10m in [{lo:.2f},{hi:.2f}]')
print(f'mean log k  truth: block {np.log((y[blk] + 0.5) / (Om.glm_2m[blk] / 2 + M.EPS)).mean():+.2f}  ref '
      f'{np.log((y[ref] + 0.5) / (Om.glm_2m[ref] / 2 + M.EPS)).mean():+.2f} | model: block {lk(blk, pred).mean():+.2f}  ref {lk(ref, pr).mean():+.2f}')
D = pd.DataFrame({'feature': FE, 'group': [gof[f] for f in FE], 'shap_diff': d,
                  'block': X.mean().to_numpy(), 'ref': Xr.mean().to_numpy()})
print('block minus reference, mean SHAP by group (log k; <0 = this group makes 01-08 lower than comparable minutes):')
print(D.groupby('group').shap_diff.sum().sort_values().round(3).to_string())
print(D.reindex(D.shap_diff.abs().sort_values(ascending=False).index).head(12).round(3).to_string(index=False))

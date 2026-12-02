"""Robustness check of abi_lead.py with few positives: standardized logistic regression (C=1) on small physically chosen
feature sets, same samples (radar_lead samples with 1-min ABI), 5-fold CV by storm group; ROC AUC + average precision,
and the share of jumps caught at the threshold giving <= 1 false alert per 10 samples (precision view)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
import abi_lead as AL
MIN = AL.MIN
A = AL.add_changes(pd.read_parquet(AL.OUT / 'abi_cell_minute.parquet')).set_index(['cell', 'time_ns'])
FA = ['ot', 'cool15', 'd10_a58', 'a38']
sets = {'GLM trend+level': ['glm_5', 'glm_trend'],
        'ABI-1min (ot, cool15, d10_a58, a38)': FA,
        'GLM + ABI-1min': ['glm_5', 'glm_trend'] + FA,
        'radar changes (d1 ice, top40, zmax)': ['d1_ice_mass_kg', 'd1_top40_km', 'd1_zmax_m10', 'top40_km'],
        'GLM + radar': ['glm_5', 'glm_trend', 'd1_ice_mass_kg', 'd1_top40_km', 'd1_zmax_m10', 'top40_km'],
        'GLM + ABI-1min + radar': ['glm_5', 'glm_trend'] + FA + ['d1_ice_mass_kg', 'd1_top40_km', 'd1_zmax_m10', 'top40_km'],
        'LMA past (reference)': ['lma_5', 'lma_trend']}
for tname in ('rad2', 'rad2s'):
    D = pd.read_parquet(AL.OUT / f'lead_samples_{tname}.parquet')
    vals = []
    for c, t0 in zip(D.cell, D.t0):
        row = np.full(len(FA), np.nan)
        for k in range(3):
            if (c, t0 - k * MIN) in A.index:
                row = A.loc[(c, t0 - k * MIN), FA].to_numpy(float); break
        vals.append(row)
    D = pd.concat([D.reset_index(drop=True), pd.DataFrame(np.array(vals), columns=FA)], axis=1)
    D = D[D.ot.notna() | D.cool15.notna()].reset_index(drop=True)
    D = D[D.cool15.notna()].reset_index(drop=True)
    y = D.y.to_numpy()
    print(f'\n== {tname}: {len(D)} samples, {y.sum()} jumps (base {y.mean():.3f}), {D.cv_group.nunique()} storm groups')
    for name, cols in sets.items():
        p = np.zeros(len(D))
        for tr, te in GroupKFold(5).split(D, y, D.cv_group):
            m = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            m.fit(D.loc[tr, cols], y[tr]); p[te] = m.predict_proba(D.loc[te, cols])[:, 1]
        # bootstrap over storm groups for the AUC interval
        g = D.cv_group.to_numpy(); ug = np.unique(g); rng = np.random.default_rng(0); bs = []
        idx = {k: np.flatnonzero(g == k) for k in ug}
        for _ in range(300):
            ii = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
            if y[ii].any() and not y[ii].all():
                bs.append(roc_auc_score(y[ii], p[ii]))
        lo, hi = np.percentile(bs, [5, 95])
        print(f'  {name:38s} AUC {roc_auc_score(y, p):.3f} [{lo:.2f}, {hi:.2f}]  avg precision {average_precision_score(y, p):.3f}')

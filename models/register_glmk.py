"""Register the simplest baseline, LMA = k x GLM (one ratio), as a storm-viewer iteration.

python -P models/register_glmk.py
k = LMA/GLM summed over the training storms of each leave-one-storm-group-out fold (tag 'paper' minutes), so every
storm is predicted with a ratio that never saw it. Same rule as glm_times_k() in models/findings/build_findings.py.
Predictions cover the added5 table (dropout minutes still drawn); scores use the paper table like every iteration.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'storm_viewer'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402
import storm_viewer as SV  # noqa: E402

IT = 'it0_glm_times_k'
T = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'minute_table.parquet').reset_index(drop=True)
A = pd.read_parquet(ROOT / 'models' / 'cache' / 'added5' / 'minute_table.parquet').reset_index(drop=True)

k = {g: T.lma.iloc[tr].sum() / T.glm.iloc[tr].sum() for g, tr, va in R.logo_splits(T)}
pred = A.cv_group.map(k).to_numpy(float) * A.glm.to_numpy(float)
kv = np.array(list(k.values()))
print(f'k per fold: median {np.median(kv):.2f}, range {kv.min():.2f}-{kv.max():.2f}; groups without k: '
      f'{sorted(set(A.cv_group.dropna()) - set(k))}')

desc = (f'The simplest possible model: LMA flashes = k x GLM flashes, minute by minute, with one ratio k for everything. '
        f'k is the LMA/GLM ratio of all training storms (leave-one-storm-group-out, so each storm gets a k that never saw it); '
        f'k = {np.median(kv):.2f} (range {kv.min():.2f}-{kv.max():.2f} over the folds). No ABI, no geometry, no network state. '
        f'Its line is the raw GLM line scaled up, so it has the GLM shape exactly: it shows how much the models gain '
        f'over just rescaling GLM. Reference for the thesis (Findings: final model vs GLM x k: log error -0.283 [-0.352, -0.201]).')
meta = SV.register_iteration(IT, '0 · GLM × k (one ratio, baseline)', desc, A.time, pred)

# score on the paper table (minutes with ABI, paper-documented dropouts removed), like SV.rescore_all
P = T.set_index('time'); d = pd.read_parquet(SV.ITER / f'{IT}.parquet')
d = d[d.time.isin(P.index) & np.isfinite(d.pred)]
sub = P.loc[d.time].reset_index(); keep = sub.abi_age_min.notna().to_numpy()
m = R.evaluate(sub[keep].reset_index(drop=True), d.pred.to_numpy()[keep], meta['name'])
meta['metrics'] = {kk: (round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                   for kk, v in m.items() if kk != 'model'}
meta['created'] = '2026-11-01T00:00:01+00:00'          # first in the list: a baseline, not the newest iteration
(SV.ITER / f'{IT}.json').write_text(json.dumps(meta, indent=2))
print(json.dumps(meta['metrics'], indent=1))
SV.build(A)

"""Register iteration 22: final model with smaller storm objects (GLM flashes linked within 6 km instead of 12 km)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'storm_viewer'))
import pandas as pd  # noqa: E402

import storm_viewer as SV  # noqa: E402

A = pd.read_parquet(ROOT / 'models' / 'cache' / 'added5' / 'minute_table.parquet').reset_index(drop=True)
T = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'minute_table.parquet').reset_index(drop=True)
p = pd.read_parquet(ROOT / 'models' / 'preds' / 'abl_simple5_link6.parquet').set_index('time').combined.reindex(T.time).to_numpy()
desc = ('Same as 21 (final simple model), but storm objects link GLM flashes within 6 km instead of 12 km, so large '
        'storms split into cell-scale objects, each with its own distance from the network. Log error 0.389 -> 0.378 '
        '(-0.011 [-0.021, -0.002], better in 99% of storm resamples); within-storm 0.325 -> 0.313; R2 0.922 -> 0.935; '
        'RMSE15 344 -> 314; rise corr 0.562 -> 0.623; rise captured 0.64 -> 0.71; storm totals 0.154 -> 0.115. '
        'Run: RELAMPAGO_LINK_KM=6 models/ablate.py simple5_link6 --tag paper_link6.')
meta = SV.register_iteration('it22_link6', '22 · Final model with 6-km storm objects', desc, T.time, p, table=T)
print(json.dumps(meta['metrics']))
SV.build(A)

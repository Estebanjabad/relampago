"""Radar lines for the storm viewer (optional panel under each storm chart) + iteration 21 (simple5 with the
header-listed LMA station count).

python -P models/register_radar_overlays.py
RMA1 quantities over the 100-km LMA circle from the latest full radar volume that ended <= 12 min before the end of
each minute (models/radar_only.py volume_features / minute_features). No value outside radar coverage (after
2019-03-31, data gaps). The four were picked as the radar quantities most related to the LMA rate and to LMA/GLM
(10-min blocks, Spearman); none relates to the final model's remaining error by more than |0.10|.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models')); sys.path.insert(0, str(ROOT / 'storm_viewer'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import radar_only as RO  # noqa: E402
import relampago_lib as R  # noqa: E402
import storm_viewer as SV  # noqa: E402

A = pd.read_parquet(ROOT / 'models' / 'cache' / 'added5' / 'minute_table.parquet').reset_index(drop=True)
X, ok = RO.minute_features(A, RO.volume_features())
cell_km2 = R.BASE_CELL_KM ** 2
OV = [
    ('rad_area30_m40', 'Radar: area of 30-dBZ echo above the −40 °C level', 'km²', X.n_top30_above_m40 * cell_km2, 0,
     'Area (5-km cells) where the 30-dBZ echo top reaches above the −40 °C level: deep, strong updraft cores. '
     'Most related to the LMA flash rate (Spearman 0.81 per 10-min block); top input of the radar-only model.'),
    ('rad_top40_m10', 'Radar: highest 40-dBZ top above the −10 °C level', 'km', X.top40_m10, 1,
     'Height of the highest 40-dBZ echo top above the −10 °C level (km). Most related to LMA/GLM (0.47): '
     'deeper strong echo, more LMA flashes per GLM flash.'),
    ('rad_graupel', 'Radar: graupel volume (≥ 35 dBZ above −10 °C)', 'km³', np.expm1(X.v35_all), 0,
     'Volume of ≥ 35-dBZ echo above the −10 °C level (graupel proxy), km³. Related to the LMA rate (0.62).'),
    ('rad_ice', 'Radar: precipitation ice mass', 'kt', np.expm1(X.ice_all), 0,
     'Precipitation-ice mass above the 0 °C level, kilotonnes. A classic flash-rate predictor; weaker here (0.35).'),
]
for oid, name, unit, v, dec, desc in OV:
    SV.register_overlay(oid, name, unit, desc, A.time, np.where(ok, v, np.nan), dec)
    print(oid, f'minutes with value {np.isfinite(np.where(ok, v, np.nan)).mean():.3f}')

# iteration 21: simple5 with the header-listed station count (leak-free network feature)
T = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'minute_table.parquet').reset_index(drop=True)
p = pd.read_parquet(ROOT / 'models' / 'preds' / 'abl_simple5_hdr.parquet').set_index('time').combined.reindex(T.time).to_numpy()
desc = ('Same as 20 (simple5), but the LMA station count comes from each 10-min LMA file header (stations listed for '
        'that file, fixed before any flash is located) instead of being inferred from the located sources, which rises '
        'with lightning activity and so partly measures the truth. Log error 0.389 vs 0.383 (+0.006 [-0.005, +0.018], '
        'not significant); rise corr 0.562 vs 0.560; RMSE15 344 = 344; storm totals closer (median |log| 0.154 vs 0.170). '
        'Without any station feature: 0.408.')
meta = SV.register_iteration('it21_simple5_header', '21 · Simplified model, station count from LMA file headers', desc,
                             T.time, p, table=T)
print(json.dumps(meta['metrics']))
SV.build(A)

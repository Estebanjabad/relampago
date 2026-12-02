"""Export the final model's inputs (exactly as models/ablate.py simple5_hdr sees them) into the self-contained package
~/relampago_final_model/data/.

python -P models/export_final_package.py        (env RELAMPAGO_EXPORT_TAG=paper for the old 12-km objects)
Final model = it7 storm-object model, tag 'paper', extra ABI channels, LMA network state from the LMA file headers,
1 seed, simple background model, without the regional / time-of-day / ABI-C13 feature groups (iteration 21).
"""
import os
import sys
from pathlib import Path

os.environ['RELAMPAGO_EXTRA_ABI'] = '1'; os.environ['RELAMPAGO_NETWORK'] = '1'
os.environ['RELAMPAGO_NET_SOURCE'] = 'header'
for k in ('RELAMPAGO_RADAR', 'RELAMPAGO_TARGET_MIN_AREA'):
    os.environ.pop(k, None)
ROOT = Path(__file__).resolve().parent.parent
TAG = os.environ.get('RELAMPAGO_EXPORT_TAG', 'paper_link6')     # final model since 2026-12-01: 6-km storm objects
os.environ.setdefault('RELAMPAGO_LINK_KM', '6' if TAG.endswith('link6') else '12')
sys.argv = [sys.argv[0], TAG]
sys.path.insert(0, str(ROOT / 'models'))
import it7_objects_l2 as M  # noqa: E402  (builds the feature tables for tag 'paper')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402

OUT = Path.home() / 'relampago_final_model' / 'data'
OUT.mkdir(parents=True, exist_ok=True)

# feature groups removed in the final model (same lists as models/ablate.py GROUPS)
DROP = {'log_reg_glm_10m', 'share_of_region', 'n_obj', 'solar_zenith',
        'fp_min_tb', 'fp_mean_cell_min_tb', 'fp_cold50', 'fp_cold60', 'fp_cells_le_60', 'fp_d_min_tb', 'fp_d_cold60',
        'abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'd_abi_min_tb'}
F_ABI = [f for f in M.OF_ABI if f not in DROP]
F_GLM = [f for f in M.OF_GLM if f not in DROP]
assert len(F_ABI) == 50 and len(F_GLM) == 38 and set(F_GLM) <= set(F_ABI), (len(F_ABI), len(F_GLM))

T, O = M.T, M.O
O_cols = ['time_ns', 'obj', 'trow', 'cv_group', 'lma', 'glm_1m', 'glm_2m'] + F_ABI
O[O_cols].to_parquet(OUT / 'objects.parquet', index=False)
T_cols = ['time', 'cv_group', 'lma', 'glm', 'glm_10m', 'lma_bg', 'abi_age_min']
T[T_cols].to_parquet(OUT / 'minutes.parquet', index=False)
z = np.load(R.ABI_CACHE, allow_pickle=False)
pd.DataFrame({'scan_time': pd.to_datetime(z['times'], utc=True)}).to_parquet(OUT / 'abi_scan_times.parquet', index=False)
pd.DataFrame({'feature': F_ABI, 'in_glm_only_model': [f in F_GLM for f in F_ABI]}).to_csv(OUT / 'feature_list.csv', index=False)
print(f'objects {len(O)} x {len(O_cols)} | minutes {len(T)} | scans {len(z["times"])} | features ABI {len(F_ABI)} GLM {len(F_GLM)} -> {OUT}')

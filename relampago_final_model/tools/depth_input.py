"""Stage 2: the predicted flash altitude and cloud depth (stage 1, tools/flash_height.py, GLM+ABI+ERA5 version) as inputs
to the final model. Not nested (stage-1 predictions for training storms saw the held-out storm's altitudes), which can
only favour the new inputs. Run: python -E -P tools/depth_input.py  (from relampago_final_model/)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import final_model as FM  # noqa: E402
import metrics as MET  # noqa: E402

O = FM.O.copy(); X = pd.read_parquet(HERE / 'predictions' / 'object_extras.parquet')
O['p_alt'] = pd.read_parquet(HERE / 'predictions' / 'flash_height_oof.parquet').oof_alt_3.to_numpy()
O['p_depth'] = X.e_ztop_est.to_numpy() - O.p_alt; O['e_ztop_est'] = X.e_ztop_est.to_numpy()
FM.O = O; T = FM.T; has = T.abi_age_min.notna().to_numpy(); Tk = T[has].reset_index(drop=True)
F = FM.F_ABI + ['p_alt', 'p_depth', 'e_ztop_est']
new = (FM.run(has, F, FM.BG_FEATURES, True) + FM.run(has, F, FM.BG_FEATURES, False)) / 2
final = pd.read_parquet(HERE / 'predictions' / 'final_predictions.parquet').pred.to_numpy()
res = {}
for lab, pr in (('final', final), ('with depth', new)):
    r = MET.evaluate(Tk, pr[has], lab)
    y = MET.block_sums(Tk, Tk.lma).v.to_numpy(); q = MET.block_sums(Tk, pr[has]); a = y >= 100
    day = pd.Series(q.index[a].tz_convert(None) - pd.Timedelta(hours=12)).dt.normalize().dt.strftime('%m-%d').to_numpy()
    by = pd.Series((np.log1p(q.v.to_numpy()) - np.log1p(y))[a]).groupby(day).mean()
    res[lab] = dict(log_error=round(float(r['logRMSE_10min_active']), 4), R2_15min=round(float(r['R2_15min']), 4),
                    rise_corr=round(float(r['rise_corr_big']), 4),
                    days={d: round(float(np.exp(by.get(d, np.nan))), 2) for d in ('12-11', '01-08', '12-20', '02-22', '03-31', '12-04')})
    print(lab, res[lab], flush=True)
d, ci, f = MET.storm_bootstrap(Tk, final[has], new[has])
res['diff'] = dict(diff=round(d, 4), ci95=[round(float(c), 4) for c in ci], share_better=round(f, 3)); print(res['diff'])
(HERE / 'predictions' / 'depth_input.json').write_text(json.dumps(res, indent=1))

"""Do we need the average? The final model's offset and plain LightGBM models scored alone (same everything else).
Run: python -E -P tools/single_models.py   (from relampago_final_model/) -> predictions/single_models.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import final_model as FM  # noqa: E402
import metrics as MET  # noqa: E402

T = FM.T
has = T.abi_age_min.notna().to_numpy(); allm = np.ones(len(T), bool)
pred = {}
for name, off in (('offset', True), ('plain', False)):
    g = FM.run(allm, FM.F_GLM, FM.BG_FEATURES, off); a = FM.run(has, FM.F_ABI, FM.BG_FEATURES, off)
    pred[name] = np.where(has, a, g)
pred['average (final)'] = (pred['offset'] + pred['plain']) / 2
ok = has; Tk = T[ok].reset_index(drop=True); res = {}
for lab, p in pred.items():
    r = MET.evaluate(Tk, p[ok], lab); st, wi = MET.storm_level_split(T, ok, p)
    res[lab] = dict(log_error=round(r['logRMSE_10min_active'], 4), storm=round(st, 4), within=round(wi, 4), R2_15min=round(r['R2_15min'], 4),
                    RMSE_15min=round(r['RMSE_15min'], 1), rise_corr=round(r['rise_corr_big'], 4), rise_captured=round(r['rise_captured_median'], 3),
                    storm_totals=round(r['storm_total_abs_log_ratio_median'], 4))
    if lab != 'average (final)':
        d, ci, f = MET.storm_bootstrap(Tk, pred['average (final)'][ok], p[ok])
        res[lab]['vs_final'] = dict(diff=round(d, 4), ci95=[round(float(c), 4) for c in ci], share_better=round(f, 3))
    print(lab, res[lab], flush=True)
(HERE / 'predictions' / 'single_models.json').write_text(json.dumps(res, indent=1))

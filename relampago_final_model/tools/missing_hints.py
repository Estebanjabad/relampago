"""Can the model be told it may be missing flashes? Adds ABI cold-cloud hints per object to the final model:
cold-cloud area (<= -50 / -60 C) within 30 km, that area per GLM flash, coldest top, and the cold area 30 min earlier
(cold before GLM flashes). Same recipe and folds as final_model.py.
Run: python -E -P tools/missing_hints.py  (from relampago_final_model/; needs the ABI cell caches and the object positions)"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
os.environ.setdefault('RELAMPAGO_RAW_ABI', str(Path.home() / 'relampago_p10_work' / 'raw' / 'abi'))
sys.path.insert(0, str(HERE))
import final_model as FM  # noqa: E402
import metrics as MET  # noqa: E402
from relampago import abi as A, config as C  # noqa: E402

MIN = 60_000_000_000; R = 30.0
O = FM.O
pos = pd.read_parquet(Path.home() / 'models' / 'cache' / 'paper_link6' / 'objects.parquet', columns=['time_ns', 'obj', 'cx', 'cy'])
O = O.merge(pos, on=['time_ns', 'obj'], how='left'); assert O.cx.notna().all()
c13, _ = A.load_caches(); st = c13['times']
centers = -C.RADIUS_KM + (np.arange(C.NB) + 0.5) * C.BASE_CELL_KM
CY, CX = (a.ravel() for a in np.meshgrid(centers, centers, indexing='ij'))
n50, n60 = (c13[k].reshape(len(st), -1).astype(float) for k in ('n_le_50', 'n_le_60'))
mtb = c13['min_tb'].reshape(len(st), -1).astype(float)


def scan_of(t):
    p = np.searchsorted(st, t, side='right') - 1
    ok = (p >= 0) & ((t - st[np.clip(p, 0, None)]) / MIN <= C.MAX_ABI_AGE_MIN)
    return np.clip(p, 0, None), ok


t = O.time_ns.to_numpy() + MIN; p, ok = scan_of(t); pl, okl = scan_of(t - 30 * MIN)
out = np.full((len(O), 4), np.nan)
fp = ((O.cx.to_numpy()[:, None] - CX) ** 2 + (O.cy.to_numpy()[:, None] - CY) ** 2 <= R * R)   # rows x cells
for col, (pp, oo, arr, red) in enumerate([(p, ok, n50, 'sum'), (p, ok, n60, 'sum'), (p, ok, mtb, 'min'), (pl, okl, n50, 'sum')]):
    for k in np.unique(pp[oo]):
        rows = np.flatnonzero(oo & (pp == k)); v = arr[k]
        if red == 'sum':
            out[rows, col] = np.log1p((fp[rows] * v).sum(1))
        else:
            out[rows, col] = np.where(fp[rows] & np.isfinite(v), v, np.inf).min(1)   # cells with no pixels are NaN
out[~np.isfinite(out)] = np.nan
O['h_cold50'], O['h_cold60'], O['h_mintb'], O['h_cold50_lag30'] = out.T
O['h_cold_per_glm'] = O.h_cold50 - O.log_glm_10m
HINTS = ['h_cold50', 'h_cold60', 'h_mintb', 'h_cold50_lag30', 'h_cold_per_glm']
print(O[HINTS].describe().round(2).T[['count', 'mean', 'min', 'max']], flush=True)
FM.O = O.drop(columns=['cx', 'cy'])

T = FM.T; has = T.abi_age_min.notna().to_numpy(); Tk = T[has].reset_index(drop=True)
F = FM.F_ABI + HINTS
new = (FM.run(has, F, FM.BG_FEATURES, True) + FM.run(has, F, FM.BG_FEATURES, False)) / 2
final = pd.read_parquet(HERE / 'predictions' / 'final_predictions.parquet').pred.to_numpy()
res = {}
for lab, pr in (('final', final), ('with hints', new)):
    r = MET.evaluate(Tk, pr[has], lab); s, w = MET.storm_level_split(T, has, pr)
    y = MET.block_sums(Tk, Tk.lma).v.to_numpy(); q = MET.block_sums(Tk, pr[has]); a = y >= 100
    day = pd.Series(q.index[a].tz_convert(None) - pd.Timedelta(hours=12)).dt.normalize().dt.strftime('%m-%d').to_numpy()
    e = (np.log1p(q.v.to_numpy()) - np.log1p(y))[a]
    by = pd.Series(e).groupby(day).mean()
    res[lab] = dict(log_error=round(float(r['logRMSE_10min_active']), 4), storm=round(s, 4), within=round(w, 4),
                    R2_15min=round(float(r['R2_15min']), 4), rise_corr=round(float(r['rise_corr_big']), 4),
                    ratio_glm_blind={d: round(float(np.exp(by.get(d, np.nan))), 2) for d in ('12-11', '02-22', '12-20', '01-08', '03-16', '12-04')})
    print(lab, res[lab], flush=True)
d, ci, f = MET.storm_bootstrap(Tk, final[has], new[has])
res['diff'] = dict(diff=round(d, 4), ci95=[round(float(c), 4) for c in ci], share_better=round(f, 3)); print(res['diff'])
(HERE / 'predictions' / 'missing_hints.json').write_text(json.dumps(res, indent=1))

"""Compact model (one feature per near-duplicate group, models/ablate.py compact31) vs the current final model
(simple5 with header station counts, abl_simple5_hdr). Tag paper, minutes with ABI, storm bootstrap.
Keep rule: log error rises by < 0.005 AND rise corr falls by < 0.01.

python -P models/eval_compact.py [candidate=compact31] [reference=simple5_hdr]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402
from eval_network import decomp  # noqa: E402

cand, ref = (sys.argv[1:] + ['compact31', 'simple5_hdr'][len(sys.argv[1:]):])[:2]
P = ROOT / 'models' / 'preds'
T = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'minute_table.parquet').reset_index(drop=True)
ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
on = lambda n: pd.read_parquet(P / f'abl_{n}.parquet').set_index('time')['combined'].reindex(T.time).to_numpy()
pr, pc = on(ref), on(cand)
rows, res = [], {}
for n, p in ((ref, pr), (cand, pc)):
    r = R.evaluate(Tk, p[ok], n); res[n] = r
    rows.append({'run': n, 'log error': round(r['logRMSE_10min_active'], 3), 'storm / within': decomp(T, ok, p),
                 'R2 15min': round(r['R2_15min'], 3), 'RMSE 15min': round(r['RMSE_15min']), 'rise corr': round(r['rise_corr_big'], 3),
                 'rise captured': round(r['rise_captured_median'], 3), 'storm total |log|': round(r['storm_total_abs_log_ratio_median'], 3)})
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).to_string(index=False))
m, ci, f = R.storm_bootstrap(Tk, pr[ok], pc[ok])
dl = res[cand]['logRMSE_10min_active'] - res[ref]['logRMSE_10min_active']
dr = res[cand]['rise_corr_big'] - res[ref]['rise_corr_big']
print(f'\n{cand} - {ref}: log error {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], better in {f:.0%} of storm resamples; rise corr {dr:+.3f}')
print('KEEP (within tolerance)' if dl < 0.005 and dr > -0.01 else 'DO NOT KEEP (outside tolerance)')
S = pd.DataFrame({'storm': T.cv_group[ok], 'lma': T.lma[ok], ref: pr[ok], cand: pc[ok]}).groupby('storm').sum()
S = S[S.lma >= 1000]
for n in (ref, cand):
    S[n] = (S[n] / S.lma).round(2)
S['diff'] = (S[cand] - S[ref]).round(2)
print('\nstorm totals (model / LMA), largest changes:')
print(S.reindex(S['diff'].abs().sort_values(ascending=False).index).head(10).to_string())

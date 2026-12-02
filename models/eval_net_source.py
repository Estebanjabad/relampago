"""Leakage check of the network-state feature: simple5 with the inferred station count (from LMA sources) vs the
header-listed station count (models/phase0/lma_headers.py, env RELAMPAGO_NET_SOURCE=header) vs no network feature.
Tag paper, minutes with ABI; storm bootstrap vs simple5.

python -P models/eval_net_source.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402
from eval_network import decomp  # noqa: E402

P = ROOT / 'models' / 'preds'
T = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'minute_table.parquet').reset_index(drop=True)
ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
on = lambda n: pd.read_parquet(P / f'abl_{n}.parquet').set_index('time')['combined'].reindex(T.time).to_numpy()
RUNS = {'simple5': 'inferred count (current)', 'simple5_hdr': 'header-listed count', 'simple5_nonet': 'no network feature'}
base = on('simple5'); rows = []
for n, lab in RUNS.items():
    p = on(n); r = R.evaluate(Tk, p[ok], n)
    row = {'run': lab, 'log error': round(r['logRMSE_10min_active'], 3), 'storm / within': decomp(T, ok, p),
           'R2 15min': round(r['R2_15min'], 3), 'RMSE 15min': round(r['RMSE_15min']), 'rise corr': round(r['rise_corr_big'], 3),
           'storm total |log|': round(r['storm_total_abs_log_ratio_median'], 3)}
    if n != 'simple5':
        m, ci, f = R.storm_bootstrap(Tk, base[ok], p[ok])
        row['d log vs current [95% CI]'] = f'{m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]'
    rows.append(row)
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).to_string(index=False))

# per storm: total ratio under each feature (storms >= 1000 LMA flashes)
S = pd.DataFrame({'storm': T.cv_group[ok], 'lma': T.lma[ok], **{n: on(n)[ok] for n in RUNS}}).groupby('storm').sum()
S = S[S.lma >= 1000]
for n in RUNS:
    S[n] = (S[n] / S.lma).round(2)
print(S.sort_values('simple5').to_string())

"""Object-definition test: compare a variant's predictions with the final model (abl_simple5_hdr), tag paper minutes.

python -P models/eval_objects.py abl_simple5_link6.parquet [reference.parquet]
Prints the fixed metric set, storm/within split, storm bootstrap, and per-storm-day totals for the largest days.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import relampago_lib as R  # noqa: E402
from eval_network import decomp  # noqa: E402

NEW = sys.argv[1]; REF = sys.argv[2] if len(sys.argv) > 2 else 'abl_simple5_hdr.parquet'
T = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'minute_table.parquet').reset_index(drop=True)
OK = T.abi_age_min.notna().to_numpy(); TK = T[OK].reset_index(drop=True)
P = lambda f: pd.read_parquet(ROOT / 'models' / 'preds' / f).set_index('time').combined.reindex(T.time).to_numpy()
ref, new = P(REF), P(NEW)
print(f'missing preds: ref {np.isnan(ref[OK]).sum()} new {np.isnan(new[OK]).sum()}')
rows = []
for name, p in ((REF, ref), (NEW, new)):
    r = R.evaluate(TK, p[OK], name)
    rows.append({'model': name, 'log': r['logRMSE_10min_active'], 'storm/within': decomp(T, OK, p),
                 'R2_15': r['R2_15min'], 'RMSE_15': r['RMSE_15min'], 'rise_corr': r['rise_corr_big'],
                 'rise_capt': r['rise_captured_median'], 'storm_tot': r['storm_total_abs_log_ratio_median'], 'sum': r['sum_ratio']})
pd.set_option('display.width', 220)
print(pd.DataFrame(rows).set_index('model').round(3).to_string())
m, ci, fr = R.storm_bootstrap(TK, ref[OK], new[OK])
print(f'\nnew - ref log error {m:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}], new better in {fr:.0%} of storm resamples')
day = (T.time - pd.Timedelta(hours=12)).dt.strftime('%m-%d')
S = pd.DataFrame({'day': day[OK], 'lma': T.lma[OK], 'ref': ref[OK], 'new': new[OK]}).groupby('day').sum()
S = S[S.lma >= 20000].assign(ref_ratio=lambda d: d.ref / d.lma, new_ratio=lambda d: d.new / d.lma)
print('\nstorm days with >= 20k LMA flashes (model / LMA):')
print(S[['lma', 'ref_ratio', 'new_ratio']].round(2).to_string())
print(f'median |log ratio| big days: ref {np.median(np.abs(np.log(S.ref_ratio))):.3f} new {np.median(np.abs(np.log(S.new_ratio))):.3f}')

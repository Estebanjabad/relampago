"""Score ablation runs (models/preds/abl_*.parquet) against 17a (it7_paper_xabi_net) on tag paper, minutes with ABI.
Rule for keeping a simplification: log error rises by < 0.005 AND rise corr falls by < 0.01.

python -P models/eval_final.py [name ...]      (default: every abl_*.parquet)  -> models/preds/ablation_table.csv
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
TAG = 'paper'
MAX_DLOG, MAX_DRISE = 0.005, 0.01


def main(names):
    T = pd.read_parquet(ROOT / 'models' / 'cache' / TAG / 'minute_table.parquet').reset_index(drop=True)
    ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
    on = lambda f: pd.read_parquet(P / f).set_index('time')['combined'].reindex(T.time).to_numpy()
    base = on(f'it7_{TAG}_xabi_net.parquet')
    names = names or sorted(p.stem[4:] for p in P.glob('abl_*.parquet'))
    rb = R.evaluate(Tk, base[ok], '17a')
    rows = []
    for n in ['17a (reference)'] + names:
        p = base if n == '17a (reference)' else on(f'abl_{n}.parquet')
        r = R.evaluate(Tk, p[ok], n)
        row = {'run': n, 'log error': r['logRMSE_10min_active'], 'storm / within': decomp(T, ok, p),
               'R2 15min': r['R2_15min'], 'RMSE 15min': r['RMSE_15min'], 'rise corr': r['rise_corr_big'],
               'rise captured': r['rise_captured_median'], 'storm total |log|': r['storm_total_abs_log_ratio_median']}
        if n != '17a (reference)':
            m, ci, f = R.storm_bootstrap(Tk, base[ok], p[ok])
            row.update({'d log': m, 'CI lo': ci[0], 'CI hi': ci[1], 'max |diff| vs 17a': float(np.nanmax(np.abs(p - base)))})
            row['keep?'] = 'yes' if (r['logRMSE_10min_active'] - rb['logRMSE_10min_active'] < MAX_DLOG and
                                     rb['rise_corr_big'] - r['rise_corr_big'] < MAX_DRISE) else 'no'
        rows.append(row)
    S = pd.DataFrame(rows).set_index('run')
    pd.set_option('display.width', 250)
    print(S.round(3).to_string())
    S.to_csv(P / 'ablation_table.csv')


if __name__ == '__main__':
    main(sys.argv[1:])

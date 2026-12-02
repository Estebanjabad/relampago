"""Compare prediction files with iteration 14 (models/preds/it12_<tag>.parquet) on minutes with ABI, plus blends.

python -P models/flash_level/evaluate.py <tag> <pred_name> [<pred_name> ...]     (pred_name = file stem in models/preds)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402

COLS = ['logRMSE_10min_active', 'storm_total_abs_log_ratio_median', 'storm_total_ratio_IQR', 'rise_corr_big',
        'rise_captured_median', 'RMSE_15min', 'RMSE_15min_no_0125', 'R2_15min', 'sum_ratio']


def load(name, T):
    p = pd.read_parquet(ROOT / 'models' / 'preds' / f'{name}.parquet')
    assert (p.time.values == T.time.values).all()
    return p.pred.to_numpy() if 'pred' in p else p.combined.to_numpy()


def main(tag, names):
    T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
    ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
    base = load(f'it12_{tag}', T); it7 = load(f'it7_{tag}', T)
    preds = {'it14 (current best)': base, 'it7 (objects, part of it14)': it7}
    for n in names:
        p = load(n, T); preds[n] = p
        for w in (0.35, 0.5):
            preds[f'{1 - w:.2f}*it14 + {w:.2f}*{n}'] = (1 - w) * base + w * p
    rows = [R.evaluate(Tk, p[ok], k) for k, p in preds.items()]
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows).set_index('model')[COLS].round(3).to_string())
    for k, p in preds.items():
        if k.startswith('it14'):
            continue
        m, ci, f = R.storm_bootstrap(Tk, base[ok], p[ok])
        print(f'logRMSE {k} - it14: {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% of samples better)')
    # per storm totals
    S = pd.DataFrame({'g': Tk.cv_group, 'lma': Tk.lma, 'glm': Tk.glm, **{k[:22]: p[ok] for k, p in list(preds.items())[:3]}}).groupby('g').sum()
    S = S[S.lma >= 5000]
    for c in S.columns[2:]:
        S[c] = S[c] / S.lma
    S.insert(2, 'lma/glm', S.lma / S.glm)
    print('\nstorm totals pred/LMA:'); print(S.round(2).sort_values('lma/glm').to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])

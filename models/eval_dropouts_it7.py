"""Lean dropout test: it7 alone (network + extra ABI) trained with vs without LMA station dropouts,
scored on the same minutes (added5 minutes minus dropouts, with ABI). Reference: A+4 blend (it16b).

python -P models/eval_dropouts_it7.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402
from eval_network import COLS, decomp  # noqa: E402

P = ROOT / 'models' / 'preds'


def main():
    T = pd.read_parquet(ROOT / 'models' / 'cache' / 'drop' / 'minute_table.parquet').reset_index(drop=True)
    ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
    on = lambda f, c='combined': pd.read_parquet(P / f).set_index('time')[c].reindex(T.time).to_numpy()
    C = {'it16b blend (with dropouts)': on('cand_A_4_added5.parquet', 'pred'),
         'it7 net+xabi (with dropouts)': on('it7_added5_xabi_net.parquet'),
         'it7 net+xabi (dropouts removed)': on('it7_drop_xabi_net.parquet')}
    base = C['it7 net+xabi (with dropouts)']
    rows = []
    for k, p in C.items():
        r = R.evaluate(Tk, p[ok], k); r['storm / within'] = decomp(T, ok, p); rows.append(r)
    pd.set_option('display.width', 260)
    print(pd.DataFrame(rows).set_index('model')[COLS + ['storm / within']].round(3).to_string()); print()
    for k in ['it7 net+xabi (dropouts removed)', 'it16b blend (with dropouts)']:
        m, ci, f = R.storm_bootstrap(Tk, base[ok], C[k][ok])
        print(f'logRMSE {k:34s} - it7 net+xabi with dropouts: {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% better)')


if __name__ == '__main__':
    main()

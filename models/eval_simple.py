"""Simplified-model comparison on the dropout-cleaned minutes (tag drop, minutes with ABI).
python -P models/eval_simple.py [extra preds file:label ...]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402
from eval_network import COLS, decomp  # noqa: E402

P = ROOT / 'models' / 'preds'


def main(extra):
    T = pd.read_parquet(ROOT / 'models' / 'cache' / 'drop' / 'minute_table.parquet').reset_index(drop=True)
    ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
    on = lambda f, c: pd.read_parquet(P / f).set_index('time')[c].reindex(T.time).to_numpy()
    C = {'it16b blend (best)': on('cand_A_4_added5.parquet', 'pred'),
         'it7 alone (simplified)': on('it7_drop_xabi_net.parquet', 'combined')}
    for e in extra:
        f, lab = e.split(':', 1); C[lab] = on(f, 'pred')
    rows = []
    for k, p in C.items():
        r = R.evaluate(Tk, p[ok], k); r['storm / within'] = decomp(T, ok, p); rows.append(r)
    pd.set_option('display.width', 260)
    print(pd.DataFrame(rows).set_index('model')[COLS + ['storm / within']].round(3).to_string()); print()
    base = C['it7 alone (simplified)']
    for k in list(C)[:1] + list(C)[2:]:
        m, ci, f = R.storm_bootstrap(Tk, base[ok], C[k][ok])
        print(f'logRMSE {k:30s} - it7 alone: {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% better)')


if __name__ == '__main__':
    main(sys.argv[1:])

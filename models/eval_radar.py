"""Supplemental radar model: it7 (network + extra ABI, tag drop) with vs without RMA1 radar features,
scored on the same minutes = minutes with ABI and a radar volume that ended <= 12 min before the end of the minute.

python -P models/eval_radar.py [tag]      (needs models/preds/it7_<tag>_xabi_net.parquet and it7_<tag>_xabi_net_rad.parquet)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402
import relampago_radar as RR  # noqa: E402
from eval_network import COLS, decomp  # noqa: E402

P = ROOT / 'models' / 'preds'


def radar_minutes(T, max_age_min=12):
    st = RR.load_cache()['times']
    end = T.time.astype('int64').to_numpy() + 60_000_000_000
    pos = np.searchsorted(st, end, side='right') - 1
    age = (end - st[np.clip(pos, 0, None)]) / 60_000_000_000
    return (pos >= 0) & (age <= max_age_min)


def main(tag='drop'):
    T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
    rad = radar_minutes(T)
    ok = T.abi_age_min.notna().to_numpy() & rad
    print(f'minutes with radar {rad.mean():.3f}; LMA flashes on scored minutes {T.lma[ok].sum() / T.lma.sum():.3f} of all')
    Tk = T[ok].reset_index(drop=True)
    on = lambda f: pd.read_parquet(P / f).set_index('time')['combined'].reindex(T.time).to_numpy()
    C = {'it7 net+xabi': on(f'it7_{tag}_xabi_net.parquet'), 'it7 net+xabi + RADAR': on(f'it7_{tag}_xabi_net_rad.parquet')}
    rows = []
    for k, p in C.items():
        r = R.evaluate(Tk, p[ok], k); r['storm / within'] = decomp(T, ok, p); rows.append(r)
    pd.set_option('display.width', 260)
    print(pd.DataFrame(rows).set_index('model')[COLS + ['storm / within']].round(3).to_string()); print()
    base, new = C['it7 net+xabi'], C['it7 net+xabi + RADAR']
    m, ci, f = R.storm_bootstrap(Tk, base[ok], new[ok])
    print(f'logRMSE radar - no radar: {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% of samples better)\n')
    # per-storm totals (pred / LMA) on scored minutes, storm groups with >= 1000 LMA flashes.
    # Under-predicted / over-predicted are defined by the BASELINE (< 0.85 / > 1.15). Selecting on the baseline's own error
    # favours any change (regression to the mean), so judge mainly by the all-storm column and by the over-predicted group.
    D = pd.DataFrame({'storm': T.cv_group[ok], 'lma': T.lma[ok], 'base': base[ok], 'rad': new[ok]})
    D = D.groupby('storm').sum(); D = D[D.lma >= 1000]
    D['base/LMA'] = D.base / D.lma; D['rad/LMA'] = D.rad / D.lma
    D['group'] = np.select([D['base/LMA'] < 0.85, D['base/LMA'] > 1.15], ['under', 'over'], '')
    print(D.sort_values('base/LMA')[['lma', 'base/LMA', 'rad/LMA', 'group']].round(2).to_string())
    la = lambda c: np.abs(np.log(D[c]))
    for name, m in [('all storms', np.ones(len(D), bool)), ('under-predicted', D.group == 'under'),
                    ('over-predicted', D.group == 'over'), ('rest', D.group == '')]:
        print(f'median |log(pred/LMA)|  {name:16s} ({int(m.sum()):2d}): {la("base/LMA")[m].median():.3f} -> {la("rad/LMA")[m].median():.3f}')

if __name__ == '__main__':
    main(*sys.argv[1:])

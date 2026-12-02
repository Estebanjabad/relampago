"""Compare models trained on the dropout-cleaned truth (tag drop) with it14 and option A, on the same minutes
(the drop minute table = added5 minutes minus LMA station dropouts), minutes with ABI.

python -P models/eval_dropouts.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402
from eval_network import COLS, decomp, nuevo_minutes  # noqa: E402

P = ROOT / 'models' / 'preds'


def main():
    T = pd.read_parquet(ROOT / 'models' / 'cache' / 'drop' / 'minute_table.parquet').reset_index(drop=True)
    T0 = pd.read_parquet(ROOT / 'models' / 'cache' / 'added5' / 'minute_table.parquet').reset_index(drop=True)
    gone = ~T0.time.isin(T.time)
    print(f'dropout cleaning removed {gone.sum()} minutes, {int(T0.lma[gone].sum())} LMA flashes '
          f'({T0.lma[gone].sum() / T0.lma.sum() * 100:.1f}%), {int(T0.glm[gone].sum())} GLM flashes')
    assert T.time.isin(T0.time).all()
    ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
    on = lambda f: pd.read_parquet(P / f).set_index('time').pred.reindex(T.time).to_numpy()

    def blend(it7file, nudir, col='combined'):
        a = pd.read_parquet(P / it7file); assert (a.time.values == T.time.values).all(); a = a[col].to_numpy()
        nu = nuevo_minutes(ROOT / nudir / 'oof_predictions_regional.csv', T.time)
        return 0.65 * a + 0.35 * np.where(np.isfinite(nu), nu, a)

    def flash(v):
        a = pd.read_parquet(P / f'flash_drop{v}.parquet').pred.to_numpy(); b = pd.read_parquet(P / f'flash_drop_poisson{v}.parquet').pred.to_numpy()
        return (a + b) / 2
    C = {'it14 (trained with dropouts)': on('it12_added5.parquet'),
         'A: network state (trained with dropouts)': on('cand_A_added5.parquet'),
         'D: it14 recipe, dropouts removed': blend('it7_drop.parquet', 'results_nuevo_10min_drop'),
         'D+A: dropouts removed + network state': blend('it7_drop_net.parquet', 'results_nuevo_10min_drop_net')}
    C['D+A + 0.35 flash (dropouts removed, network)'] = 0.65 * C['D+A: dropouts removed + network state'] + 0.35 * flash('_net')
    C['D + 0.35 flash (dropouts removed)'] = 0.65 * C['D: it14 recipe, dropouts removed'] + 0.35 * flash('')
    base = C['it14 (trained with dropouts)']
    rows = []
    for k, p in C.items():
        r = R.evaluate(Tk, p[ok], k); r['storm / within'] = decomp(T, ok, p); rows.append(r)
    pd.set_option('display.width', 260)
    print(pd.DataFrame(rows).set_index('model')[COLS + ['storm / within']].round(3).to_string()); print()
    for k, p in list(C.items())[1:]:
        m, ci, f = R.storm_bootstrap(Tk, base[ok], p[ok])
        print(f'logRMSE {k:46s} - it14: {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% of samples better)')
    S = pd.DataFrame({'g': T.cv_group, 'lma': T.lma, **{k.split(':')[0]: p for k, p in C.items()}})[ok].groupby('g').sum()
    S = S[S.lma >= 3000]
    for c in S.columns[1:]:
        S[c] = S[c] / S.lma
    print('\nstorm totals pred/LMA:'); print(S.round(2).to_string())
    for k, p in C.items():
        if k.startswith(('D', 'D+A')):
            slug = k.split(':')[0].replace(' ', '').replace('+', '_').replace('(', '').replace(')', '').replace(',', '')[:30]
            pd.DataFrame({'time': T.time, 'pred': p}).to_parquet(P / f'cand_{slug}_drop.parquet')


if __name__ == '__main__':
    main()

"""Option A (network state) and strategy 4 (extra ABI channels): blends in the it14 recipe and comparison with it14.

python -P models/eval_network.py <tag>     (needs it7_<tag>{_net,_xabi,_xabi_net}, results_nuevo_10min_net, flash_<tag>_* variants)
  -> models/preds/<name>_<tag>.parquet for every candidate (time, pred[, pred_full_network])
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402

COLS = ['logRMSE_10min_active', 'storm_total_abs_log_ratio_median', 'storm_total_ratio_IQR', 'rise_corr_big',
        'rise_captured_median', 'RMSE_15min', 'RMSE_15min_no_0125', 'R2_15min', 'sum_ratio']
W = 0.35


def nuevo_minutes(path, times, col='nuevo'):
    o = pd.read_csv(path, parse_dates=['datetime'])
    start = o.datetime - pd.Timedelta(minutes=5)
    m = pd.DataFrame({'time': np.repeat(start.values, 10) + np.tile(np.arange(10) * np.timedelta64(1, 'm'), len(o)),
                      'pred': np.repeat(o[col].to_numpy() / 10, 10)})
    m['time'] = pd.to_datetime(m.time, utc=True)
    return m.groupby('time').pred.mean().reindex(times).to_numpy()


def decomp(T, ok, p):
    blk = T.time.dt.floor('10min')
    D = pd.DataFrame({'b': blk[ok], 'g': T.cv_group[ok], 'y': T.lma[ok], 'p': p[ok], 'n': 1}).groupby('b').agg(
        g=('g', 'first'), y=('y', 'sum'), p=('p', 'sum'), n=('n', 'sum'))
    D = D[(D.n == 10) & (D.y >= 100)]
    e = np.log1p(D.p) - np.log1p(D.y); st = e.groupby(D.g).transform('mean')
    return f'{np.sqrt((st ** 2).mean()):.3f} / {np.sqrt(((e - st) ** 2).mean()):.3f}'


def main(tag):
    T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
    ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
    P = ROOT / 'models' / 'preds'
    it7 = {k: pd.read_parquet(P / f'it7_{tag}{k}.parquet') for k in ['', '_net', '_xabi', '_xabi_net']}
    for k, d in it7.items():
        assert (d.time.values == T.time.values).all()
    nu_old = nuevo_minutes(ROOT / 'results_nuevo_10min_added5' / 'oof_predictions_regional.csv', T.time)
    nu_net = nuevo_minutes(ROOT / 'results_nuevo_10min_net' / 'oof_predictions_regional.csv', T.time)
    nu_net_full = nuevo_minutes(ROOT / 'results_nuevo_10min_net' / 'oof_predictions_regional.csv', T.time, 'nuevo_full_network')

    def blend(a, nu):
        nu = np.where(np.isfinite(nu), nu, a); return (1 - W) * a + W * nu

    def flash(v):
        a = pd.read_parquet(P / f'flash_{tag}{v}.parquet'); b = pd.read_parquet(P / f'flash_{tag}_poisson{v}.parquet')
        full = 'pred_full_network' in a and v.endswith('net')
        return (a.pred.to_numpy() + b.pred.to_numpy()) / 2, ((a.pred_full_network + b.pred_full_network).to_numpy() / 2 if full else None)

    base = pd.read_parquet(P / f'it12_{tag}.parquet').pred.to_numpy()
    C, FULL = {}, {}
    C['it14 (current best)'] = base
    C['A: it14 recipe + network state'] = blend(it7['_net'].combined.to_numpy(), nu_net)
    FULL['A: it14 recipe + network state'] = blend(it7['_net'].combined_full_network.to_numpy(), nu_net_full)
    C['4: it14 recipe + new ABI channels (it7 only)'] = blend(it7['_xabi'].combined.to_numpy(), nu_old)
    C['A+4: network + new ABI channels'] = blend(it7['_xabi_net'].combined.to_numpy(), nu_net)
    FULL['A+4: network + new ABI channels'] = blend(it7['_xabi_net'].combined_full_network.to_numpy(), nu_net_full)
    C['it7 alone + network'] = it7['_net'].combined.to_numpy()
    fn, fnf = flash('_net')
    C['flash model + network'] = fn
    for k in ['A: it14 recipe + network state', 'A+4: network + new ABI channels']:
        C[f'0.65*[{k[:3].strip(":")}] + 0.35*flash+network'] = 0.65 * C[k] + 0.35 * fn
        FULL[f'0.65*[{k[:3].strip(":")}] + 0.35*flash+network'] = 0.65 * FULL[k] + 0.35 * fnf
    rows = []
    for k, p in C.items():
        r = R.evaluate(Tk, p[ok], k); r['storm / within'] = decomp(T, ok, p); rows.append(r)
    pd.set_option('display.width', 260)
    print(pd.DataFrame(rows).set_index('model')[COLS + ['storm / within']].round(3).to_string())
    print()
    for k, p in list(C.items())[1:]:
        m, ci, f = R.storm_bootstrap(Tk, base[ok], p[ok])
        print(f'logRMSE {k:45s} - it14: {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% of samples better)')
    # per storm, network state + full-network estimate
    sys.path.insert(0, str(ROOT / 'models'))
    import lma_network as NW
    net = NW.per_minute(T)
    key = 'A: it14 recipe + network state'
    S = pd.DataFrame({'g': T.cv_group, 'lma': T.lma, 'it14': base, 'A': C[key], 'A_full': FULL[key],
                      'nst': net.net_nst_1h * T.lma})[ok].groupby('g').sum()
    S = S[S.lma >= 3000]; S['stations'] = S.nst / S.lma
    for c in ['it14', 'A', 'A_full']:
        S[c] = S[c] / S.lma
    S = S.rename(columns={'it14': 'it14 pred/LMA', 'A': 'A pred/LMA', 'A_full': 'A full-network / LMA'})
    print('\nper storm (sorted by working stations):')
    print(S.drop(columns='nst').sort_values('stations').round(2).to_string())
    for k, p in C.items():
        slug = k.split(':')[0].replace(' ', '').replace('*', '').replace('[', '').replace(']', '').replace('+', '_')[:30]
        d = {'time': T.time, 'pred': p}
        if k in FULL:
            d['pred_full_network'] = FULL[k]
        pd.DataFrame(d).to_parquet(P / f'cand_{slug}_{tag}.parquet')


if __name__ == '__main__':
    main(sys.argv[1])

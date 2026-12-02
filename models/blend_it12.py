"""Iteration-12 recipe: 0.65 * it7 (storm objects + L2) + 0.35 * NUEVO on 10-min windows (each window total spread
evenly over its 10 minutes; it7 where NUEVO has no window). Rebuilt 2026-11-23 from the previous session's m12_blend10.py.

python -P models/blend_it12.py <tag> <nuevo_results_dir> [register_id]
  reads models/cache/<tag>/minute_table.parquet, models/preds/it7_<tag>.parquet, <nuevo_results_dir>/oof_predictions_regional.csv
  -> models/preds/it12_<tag>.parquet ; prints metrics on all minutes and on Dec-Apr only (comparable with the old it12)
  register_id given: registers the blend in the storm viewer and rebuilds the page data.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'storm_viewer'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402

W_NUEVO = 0.35
COLS = ['logRMSE_10min_active', 'storm_total_abs_log_ratio_median', 'storm_total_ratio_IQR', 'rise_corr_big',
        'rise_captured_median', 'n_rises', 'RMSE_15min', 'RMSE_15min_no_0125', 'R2_15min', 'sum_ratio']


def nuevo_per_minute(path, times):
    o = pd.read_csv(path, parse_dates=['datetime'])
    start = o.datetime - pd.Timedelta(minutes=5)
    mins = pd.DataFrame({'time': np.repeat(start.values, 10) + np.tile(np.arange(10) * np.timedelta64(1, 'm'), len(o)),
                         'pred': np.repeat(o.nuevo.to_numpy() / 10, 10)})
    mins['time'] = pd.to_datetime(mins.time, utc=True)
    return mins.groupby('time').pred.mean().reindex(times).to_numpy()


def main():
    tag, nuevo_dir = sys.argv[1], Path(sys.argv[2])
    reg_id = sys.argv[3] if len(sys.argv) > 3 else None
    T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
    it7 = pd.read_parquet(ROOT / 'models' / 'preds' / f'it7_{tag}.parquet')
    assert (it7.time.values == T.time.values).all()
    l2 = it7.combined.to_numpy()
    nu = nuevo_per_minute(ROOT / nuevo_dir / 'oof_predictions_regional.csv', T.time)
    print(f'NUEVO covers {np.isfinite(nu).mean():.3f} of minutes')
    nu = np.where(np.isfinite(nu), nu, l2)
    blend = (1 - W_NUEVO) * l2 + W_NUEVO * nu
    pd.DataFrame({'time': T.time, 'pred': blend}).to_parquet(ROOT / 'models' / 'preds' / f'it12_{tag}.parquet')

    old = pd.read_parquet(ROOT / 'storm_viewer' / 'iterations' / 'it12_blend10.parquet').set_index('time').pred.reindex(T.time).to_numpy()
    ok = T.abi_age_min.notna().to_numpy()                       # the viewer scores minutes with ABI
    dec = ok & (T.time >= pd.Timestamp('2018-12-01', tz='UTC')).to_numpy() & np.isfinite(old)
    rows = [R.evaluate(T[ok].reset_index(drop=True), blend[ok], 'new it12 recipe | all minutes (Nov-Apr)'),
            R.evaluate(T[dec].reset_index(drop=True), blend[dec], 'new it12 recipe | Dec-Apr minutes'),
            R.evaluate(T[dec].reset_index(drop=True), old[dec], 'old it12 (no Nov in training) | Dec-Apr minutes')]
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows).set_index('model')[COLS].round(3).to_string())
    Td = T[dec].reset_index(drop=True)
    m, ci, f = R.storm_bootstrap(Td, old[dec], blend[dec])
    print(f'Dec-Apr logRMSE new - old {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% of bootstrap samples better)')
    # per-storm totals for the November groups
    nov = T.time < pd.Timestamp('2018-12-01', tz='UTC')
    s = pd.DataFrame({'g': T.cv_group[nov], 'lma': T.lma[nov], 'glm': T.glm[nov], 'pred': blend[nov.to_numpy()]}).groupby('g').sum()
    s = s[s.lma > 0]; s['pred/lma'] = s.pred / s.lma; s['lma/glm'] = s.lma / s.glm
    print('November storm totals:\n' + s.round(2).to_string())
    if reg_id:
        import storm_viewer as SV
        meta = SV.register_iteration(
            reg_id, '14 · Iteration 12 retrained with November 2018 (current best)',
            'Same recipe as 12 (65% storm objects + GLM L2, 35% NUEVO on 10-min windows), with November 2018 added '
            '(storms 11-10/11, 11-12, 11-26; 11-29 excluded as an LMA failure) and the ABI cache completed. '
            'November storms are now predicted out-of-fold and are part of every other storm\'s training data.',
            T.time, blend, T)
        print(json.dumps(meta['metrics'], indent=1))
        p = ROOT / 'storm_viewer' / 'iterations' / 'it12_blend10.json'; j = json.loads(p.read_text())
        j['name'] = j['name'].replace(' (current best)', ''); p.write_text(json.dumps(j, indent=2))
        SV.build(T)


if __name__ == '__main__':
    main()

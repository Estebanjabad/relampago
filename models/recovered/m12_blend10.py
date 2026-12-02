"""Blend iteration 7 (storm objects + L2) with 10-min NUEVO (each window's total spread over its 10 minutes);
compare with iteration 8 (= 7 blended with 15-min NUEVO)."""
import sys
sys.path.insert(0, '/home/ejabad')
import numpy as np, pandas as pd
import relampago_lib as R

S = '/tmp/claude-11239/-home-ejabad/84c06a6d-16e0-4c4f-82e9-bd7469acdef0/scratchpad'
T = pd.read_parquet(f'{S}/minute_table_filled.parquet').reset_index(drop=True)
l2 = pd.read_parquet(f'{S}/m6_l2_preds.parquet').combined.to_numpy()
p8 = pd.read_parquet('/home/ejabad/storm_viewer/iterations/it8_l2_blend25.parquet').set_index('time').pred.reindex(T.time).to_numpy()
nu15 = pd.read_parquet('/home/ejabad/storm_viewer/iterations/it0bF_nuevo.parquet').set_index('time').pred.reindex(T.time).to_numpy()


def per_minute(path):
    o = pd.read_csv(path, parse_dates=['datetime'])
    start = o.datetime - pd.Timedelta(minutes=5)
    mins = pd.DataFrame({'time': np.repeat(start.values, 10) + np.tile(np.arange(10) * np.timedelta64(1, 'm'), len(o)),
                         'pred': np.repeat(o.nuevo.to_numpy() / 10, 10)})
    mins['time'] = pd.to_datetime(mins.time, utc=True)
    return mins.groupby('time').pred.mean().reindex(T.time).to_numpy()


ok = np.isfinite(T.abi_age_min.to_numpy())
cols = ['logRMSE_10min_active', 'storm_total_abs_log_ratio_median', 'rise_corr_big', 'rise_captured_median', 'RMSE_15min',
        'RMSE_15min_no_0125', 'R2_15min', 'sum_ratio']
rows, preds = [R.evaluate(T[ok], p8[ok], '8 (7 + 25% NUEVO-15)'), R.evaluate(T[ok], np.where(np.isfinite(nu15), nu15, l2)[ok], 'NUEVO-15 alone')], {}
for tag in sys.argv[1:]:
    nu = per_minute(f'/home/ejabad/results_{tag}/oof_predictions_regional.csv')
    print(f'{tag}: minutes covered {np.isfinite(nu[ok]).mean():.3f}')
    nu = np.where(np.isfinite(nu), nu, l2)
    rows.append(R.evaluate(T[ok], nu[ok], f'{tag} alone'))
    for w in (0.25, 0.35):
        p = (1 - w) * l2 + w * nu
        preds[(tag, w)] = p
        rows.append(R.evaluate(T[ok], p[ok], f'7 + {w:.0%} {tag}'))
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).set_index('model')[cols].round(3).to_string())
for (tag, w), p in preds.items():
    m, ci, f = R.storm_bootstrap(T[ok], p8[ok], p[ok])
    print(f'7 + {w:.0%} {tag} vs 8: logRMSE {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% better)')
    pd.DataFrame({'time': T.time, 'pred': p}).to_parquet(f'{S}/m12_{tag}_{int(w * 100)}.parquet')

"""Radar-only model alone and blended with 17a (it7 net+xabi, drop), on minutes with ABI + radar.
python -P models/eval_radar_only.py [tag]"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import numpy as np, pandas as pd  # noqa: E401,E402
import relampago_lib as R  # noqa: E402
from eval_network import COLS, decomp  # noqa: E402
from eval_radar import radar_minutes  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else 'drop'
P = ROOT / 'models' / 'preds'
T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
ok = T.abi_age_min.notna().to_numpy() & radar_minutes(T); Tk = T[ok].reset_index(drop=True)
on = lambda f, c='combined': pd.read_parquet(P / f).set_index('time')[c].reindex(T.time).to_numpy()
a = on(f'it7_{tag}_xabi_net.parquet'); ro = on(f'radar_only_{tag}.parquet', 'pred')
C = {'17a it7 (no radar)': a, '18 it7 + radar features': on(f'it7_{tag}_xabi_net_rad.parquet'), 'radar only': ro}
for w in (0.2, 0.35, 0.5):
    C[f'{1 - w:.2f}*17a + {w:.2f}*radar-only'] = (1 - w) * a + w * ro
C['geometric 0.65/0.35'] = np.expm1(0.65 * np.log1p(a) + 0.35 * np.log1p(ro))
rows = []
for k, p in C.items():
    r = R.evaluate(Tk, p[ok], k); r['storm / within'] = decomp(T, ok, p); rows.append(r)
pd.set_option('display.width', 260)
print(pd.DataFrame(rows).set_index('model')[COLS + ['storm / within']].round(3).to_string()); print()
for k in list(C)[1:]:
    m, ci, f = R.storm_bootstrap(Tk, a[ok], C[k][ok])
    print(f'logRMSE {k:32s} - 17a: {m:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] ({f * 100:.0f}% better)')
D = pd.DataFrame({'storm': T.cv_group[ok], 'lma': T.lma[ok], 'glm': T.glm[ok], '17a': a[ok], 'radar': ro[ok],
                  'blend35': C['0.65*17a + 0.35*radar-only'][ok]}).groupby('storm').sum()
D = D[D.lma >= 1000]
for c in ['17a', 'radar', 'blend35']:
    D[c] = D[c] / D.lma
D['lma/glm'] = D.lma / D.glm
print('\npred / LMA per storm (sorted by 17a):'); print(D.sort_values('17a')[['lma', 'lma/glm', '17a', 'radar', 'blend35']].round(2).to_string())
la = lambda c, m: np.abs(np.log(D.loc[m, c])).median()
grp = {'all': D.index == D.index, 'under (17a<0.85)': D['17a'] < 0.85, 'over (17a>1.15)': D['17a'] > 1.15}
for n, m in grp.items():
    print(f'median |log ratio| {n:18s}: 17a {la("17a", m):.3f}  radar {la("radar", m):.3f}  blend35 {la("blend35", m):.3f}')

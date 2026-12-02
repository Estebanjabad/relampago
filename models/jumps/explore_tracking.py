"""Compare LMA cell tracking settings with the 6-km GLM objects on a few big storm days."""
import sys, time
sys.path.insert(0, '.'); sys.path.insert(0, 'models/jumps')
import numpy as np, pandas as pd
import relampago_lib as R
from relampago_objects import _xy
from track import track

glm, lma = R.load_flashes()
minutes = R.coverage_minutes(glm)
days = ['2018-12-13', '2019-01-25', '2019-02-08', '2019-03-07', '2019-02-11', '2018-12-20']
sel = np.zeros(len(minutes), bool)
for d in days:
    t0 = pd.Timestamp(d, tz='UTC') + pd.Timedelta(hours=12); sel |= (minutes >= t0) & (minutes < t0 + pd.Timedelta(hours=24))
mins = minutes[sel]

def stats(C, label, thr):
    tot = C.groupby('time_ns').n_1m.sum()
    act = tot[tot >= thr].index
    A = C[C.time_ns.isin(act)]
    big = A[A.n_1m >= thr]
    life = C[C.n_1m > 0].groupby('cell').time_ns.agg(lambda s: (s.max() - s.min()) / 6e10 + 1)
    bigcells = big.cell.unique()
    print(f"{label:22s} largest-share {(A.groupby('time_ns').n_1m.max() / tot[act]).median():.2f}  "
          f"cells>=thr/min {big.groupby('time_ns').size().reindex(act, fill_value=0).mean():.2f}  "
          f"spread(big) {big.spread_km.median():.1f} km  life(big cells) med {life.reindex(bigcells).median():.0f} min  "
          f"merge% {100 * big.merged.mean():.1f}")

gx, gy = _xy(glm.flash_lat, glm.flash_lon)
t = time.time()
C, _ = track(glm.time.astype('int64').to_numpy(), np.asarray(gx), np.asarray(gy), mins, 10, 6)
stats(C, 'GLM 10min/6km', 3); print(f'  ({time.time()-t:.0f}s)')
lx, ly = _xy(lma.ctr_lat, lma.ctr_lon)
for w, k in [(10, 6), (5, 6), (5, 4), (3, 4), (2, 3)]:
    t = time.time()
    C, _ = track(lma.time.astype('int64').to_numpy(), np.asarray(lx), np.asarray(ly), mins, w, k)
    stats(C, f'LMA {w}min/{k}km', 10); print(f'  ({time.time()-t:.0f}s)')

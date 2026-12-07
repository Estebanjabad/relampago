"""Sample for the build-it-yourself notebook: cleaned GLM and LMA flashes of one storm (2019-02-10, starting after a
quiet spell so object tracking starts fresh) and the pipeline's own storm objects for it (the answer key).
Run once: python -E -P learn/make_sample.py   (from relampago_final_model/; needs the raw archives on the cluster)"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('RELAMPAGO_WORK', str(Path.home() / 'relampago_thesis_work'))
os.environ.setdefault('RELAMPAGO_RAW_GLM', str(Path.home() / 'glm_l2' / 'hours'))
os.environ.setdefault('RELAMPAGO_RAW_LMA', str(Path.home() / 'lma_l2'))
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from relampago import config as C, glm as G, lma as L, tables as TB  # noqa: E402

DAY, END = pd.Timestamp('2019-02-10'), pd.Timestamp('2019-02-10 21:00', tz='UTC')
glm = G.clean_flashes([DAY]); lma, stations, missing = L.load([DAY])
g = glm[glm.distance_km <= C.GLM_OBJECT_RADIUS_KM]
# last minute before the storm with no GLM flash within 115 km in its 10-min window -> start the next minute
mins = pd.date_range('2019-02-10 16:00', '2019-02-10 19:00', freq='1min', tz='UTC')
t = g.time.astype('int64').to_numpy(); MIN = 60_000_000_000
quiet = [m for m in mins if not ((t >= m.value - 9 * MIN) & (t < m.value + MIN)).any()]
start = quiet[-1] + pd.Timedelta(minutes=1)
minutes = pd.date_range(start, END - pd.Timedelta(minutes=1), freq='1min')
gs = glm[(glm.time >= start - pd.Timedelta(minutes=10)) & (glm.time < END)].reset_index(drop=True)
ls = lma[(lma.time >= start) & (lma.time < END)].reset_index(drop=True)
_, _, O, M = TB.build_objects(minutes, gs, ls)
gu = gs[gs.distance_km <= C.GLM_OBJECT_RADIUS_KM].sort_values('time').reset_index(drop=True)   # as build_objects: the
gx, gy = C.xy_km(gu.flash_lat, gu.flash_lon); lx, ly = C.xy_km(ls.ctr_lat, ls.ctr_lon)       # members' flash numbers
pd.DataFrame({'time': gu.time, 'x': gx, 'y': gy, 'distance_km': gu.distance_km}).to_parquet(HERE / 'data' / 'glm_flashes.parquet')
pd.DataFrame({'time': ls.time, 'x': lx, 'y': ly, 'distance_km': ls.distance_km}).to_parquet(HERE / 'data' / 'lma_flashes.parquet')
O[['time_ns', 'obj', 'glm_1m', 'glm_2m', 'glm_10m', 'glm_10m_all', 'cx', 'cy', 'lma']].to_parquet(HERE / 'data' / 'expected_objects.parquet')
M.to_parquet(HERE / 'data' / 'expected_members.parquet')
print(f'sample {start:%H:%M}-{END:%H:%M} UTC: {len(gs)} GLM flashes, {len(ls)} LMA flashes, {len(O)} object-minutes, '
      f'{O.obj.nunique()} objects, LMA assigned to objects {int(O.lma.sum())}')

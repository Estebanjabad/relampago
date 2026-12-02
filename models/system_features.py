"""Two-level storm objects: features of the larger system each small storm cell belongs to.

Cells are the storm objects built with RELAMPAGO_LINK_KM = CELL_KM (e.g. 6). Each minute, the same GLM flashes (10-min
window) are also linked at SYS_KM (e.g. 12): because single linkage at CELL_KM <= SYS_KM is a finer partition, every cell
lies inside exactly one system. Per cell:
  sys_log_glm_10m_all  log1p(GLM flashes of the system in the 10-min window)
  sys_log_glm_1m       log1p(system GLM flashes in the current minute, within 100 km)
  sys_n_cells          number of cells in the system
  sys_share            cell flashes / system flashes (10 min)
  sys_spread_km        spatial spread of the system's flashes
  sys_offset_km        distance from the cell centroid to the system centroid
All causal (same window as the cell features).

python -P models/system_features.py <cell_km> <sys_km> <cache tag of the cell objects>
-> models/cache/<tag>/system_feats_<sys_km>.parquet  (time_ns, obj, features)
"""
import os
import sys
import time
from pathlib import Path

CELL_KM, SYS_KM, TAG = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
os.environ['RELAMPAGO_LINK_KM'] = str(CELL_KM)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import relampago_objects as RO  # noqa: E402

assert RO.LINK_KM == CELL_KM
CACHE = ROOT / 'models' / 'cache' / TAG
t0 = time.time()
T = pd.read_parquet(CACHE / 'minute_table.parquet')
glm, _, O, M = RO.build_objects(T.time, keep_members=True)
C = pd.read_parquet(CACHE / 'objects.parquet', columns=['time_ns', 'obj', 'glm_10m_all'])
chk = C.merge(O[['time_ns', 'obj', 'glm_10m_all']], on=['time_ns', 'obj'], suffixes=('', '_r'))
assert len(chk) == len(C) and (chk.glm_10m_all == chk.glm_10m_all_r).all(), 'cell objects do not reproduce the cache'
print(f'cells rebuilt and checked ({time.time() - t0:.0f} s): {len(O):,} cell-minutes', flush=True)

gxy = glm[['x', 'y']].to_numpy(); gns = glm.time.astype('int64').to_numpy()
in100 = (glm.distance_km <= 100).to_numpy()
M = M.sort_values(['time_ns', 'flash'], kind='stable').reset_index(drop=True)
starts = np.flatnonzero(np.r_[True, np.diff(M.time_ns.to_numpy()) != 0]); ends = np.r_[starts[1:], len(M)]
tn, ob, fl = M.time_ns.to_numpy(), M.obj.to_numpy(), M.flash.to_numpy()
sys_id = np.empty(len(M), np.int64); base = 0
for a, b in zip(starts, ends):
    xy = gxy[fl[a:b]]; n = b - a
    pairs = cKDTree(xy).query_pairs(SYS_KM, output_type='ndarray')
    if len(pairs):
        _, comp = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
    else:
        comp = np.arange(n)
    sys_id[a:b] = base + comp; base += comp.max() + 1
F = pd.DataFrame({'time_ns': tn, 'obj': ob, 'sys': sys_id, 'x': gxy[fl, 0], 'y': gxy[fl, 1],
                  'cur': (gns[fl] >= tn) & in100[fl]})
chk = F.groupby(['time_ns', 'obj'])['sys'].nunique()
assert (chk == 1).all(), 'a cell spans two systems (CELL_KM > SYS_KM?)'
S = F.groupby('sys').agg(s_n=('x', 'size'), s_1m=('cur', 'sum'), s_cx=('x', 'mean'), s_cy=('y', 'mean'),
                         s_vx=('x', 'var'), s_vy=('y', 'var'))
S['sys_n_cells'] = F.groupby('sys')['obj'].nunique()
Cl = F.groupby(['time_ns', 'obj']).agg(sys=('sys', 'first'), n=('x', 'size'), cx=('x', 'mean'), cy=('y', 'mean')).reset_index()
Cl = Cl.join(S, on='sys')
out = pd.DataFrame({'time_ns': Cl.time_ns, 'obj': Cl.obj,
                    'sys_log_glm_10m_all': np.log1p(Cl.s_n), 'sys_log_glm_1m': np.log1p(Cl.s_1m),
                    'sys_n_cells': Cl.sys_n_cells.astype(float), 'sys_share': Cl.n / Cl.s_n,
                    'sys_spread_km': np.sqrt(Cl.s_vx.fillna(0) + Cl.s_vy.fillna(0)),
                    'sys_offset_km': np.hypot(Cl.cx - Cl.s_cx, Cl.cy - Cl.s_cy)})
p = CACHE / f'system_feats_{SYS_KM:g}.parquet'
out.to_parquet(p, index=False)
print(f'-> {p} ({time.time() - t0:.0f} s) | cells per system: median {Cl.sys_n_cells.median():.0f}, '
      f'share of cell-minutes in multi-cell systems {(Cl.sys_n_cells > 1).mean():.3f}', flush=True)
print(out.describe().T[['mean', '50%', 'max']].round(3).to_string())

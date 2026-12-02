"""1-minute GOES-16 C13 features per 6-km GLM object-minute (hours with a 1-min mesoscale sector; abi1min.py grids).

Footprint: disk around the object's 10-min window centroid (objects.parquet cx, cy) of radius clip(1.5 x spread_km, 5,
20) km; ring: the next 10 km outside it. ABI scan: the one starting in minute t, else t-1.
  o_tmin, o_tp10       coldest / 10th-percentile Tb in the footprint (C)
  o_a38, o_a58         footprint area colder than -38 / -58 C (km2)
  o_ot                 median Tb of cold (< -38 C) ring pixels minus o_tmin (overshooting-top contrast)
  o_cool5/10/15        o_tmin(t) - o_tmin(t-5/10/15) of the same object id (negative = cooling)
  o_d10_a58, o_d10_ot  10-min changes (log1p for the area)
Rows: all object-minutes (footprints >= 50% inside the 200-km grid; grids padded). Output models/cache/jumps/surge/abi1min_objects.parquet.
Run: python -P models/jumps/abi_objects.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import detect as D
import radar_cells as RC
from abi_lead import load_abi

MIN = 60_000_000_000
OUT = D.CACHE / 'surge' / 'abi1min_objects.parquet'


def main():
    abi_t, abi_g = load_abi()
    abi_g = np.pad(abi_g, ((0, 0), (30, 30), (30, 30)))          # 0 = missing; lets footprints reach the grid edge
    tindex = {t: i for i, t in enumerate(abi_t)}
    G = D.glm_objects()[['cell', 'time_ns', 'n_win', 'cx', 'cy', 'spread_km']]
    G = G[G.time_ns.isin(abi_t) | (G.time_ns - MIN).isin(abi_t)].reset_index(drop=True)
    print(f'object-minutes with 1-min ABI: {len(G)}', flush=True)
    a = np.arange(-30, 31)
    DX, DY = np.meshgrid(a, a, indexing='ij'); DR = np.hypot(DX, DY)
    rows = np.full((len(G), 5), np.nan)
    for n, (t, x, y, sp) in enumerate(zip(G.time_ns.to_numpy(), G.cx.to_numpy(), G.cy.to_numpy(), G.spread_km.to_numpy())):
        k = tindex.get(t, tindex.get(t - MIN))
        r = float(np.clip(1.5 * sp, 5, 20))
        ix, iy = int((x + RC.HALF) // RC.GRID_KM), int((y + RC.HALF) // RC.GRID_KM)
        x0, y0 = ix, iy                    # padded grid: window centred on (ix, iy)
        if x0 < 0 or y0 < 0 or x0 + 61 > RC.NG + 60 or y0 + 61 > RC.NG + 60:
            continue
        tb = abi_g[k][x0:x0 + 61, y0:y0 + 61].astype(np.float32)
        tb = np.where(tb > 0, tb / 2 - 100, np.nan)
        fp = DR <= r; ring = (DR > r) & (DR <= r + 10)
        f = tb[fp]; f = f[np.isfinite(f)]
        if len(f) < 0.5 * fp.sum():
            continue
        rc = tb[ring]; rc = rc[np.isfinite(rc) & (rc < -38)]
        tmin = f.min()
        rows[n] = (tmin, np.percentile(f, 10), (f < -38).sum(), (f < -58).sum(), np.median(rc) - tmin if len(rc) >= 10 else np.nan)
    A = pd.concat([G[['cell', 'time_ns']], pd.DataFrame(rows, columns=['o_tmin', 'o_tp10', 'o_a38', 'o_a58', 'o_ot'])], axis=1)
    L = A.set_index(['cell', 'time_ns'])
    lag = lambda c, k: L[c].reindex(pd.MultiIndex.from_arrays([A.cell, A.time_ns - k * MIN])).to_numpy()
    for k in (5, 10, 15):
        A[f'o_cool{k}'] = A.o_tmin - lag('o_tmin', k)
    A['o_d10_a58'] = np.log1p(A.o_a58) - np.log1p(lag('o_a58', 10))
    A['o_d10_ot'] = A.o_ot - lag('o_ot', 10)
    A = A[A.o_tmin.notna()].reset_index(drop=True)
    A.to_parquet(OUT)
    print(f'saved {OUT}: {len(A)} rows, with 15-min cooling {A.o_cool15.notna().sum()}')
    print(A.drop(columns=['cell', 'time_ns']).describe().T[['mean', '50%']].round(2).to_string())


if __name__ == '__main__':
    main()

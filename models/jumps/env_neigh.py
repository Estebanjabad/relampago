"""Storm environment + neighbouring-storm features per 6-km GLM object-minute, for surge.py (SURGE_EXTRA).

env_*   ERA5 environment at the object centroid from the latest ERA5 time >= 60 min before the minute
        (relampago_era5.object_env: CAPE, CIN, shear 0-6 km, lapse rate, mid-level RH, freezing-level heights, EL, ...)
nb_*    other objects within 30 km at the same minute (all causal):
  nb_n          how many
  nb_glm10      their GLM flashes in the last 10 min (sum of n_win)
  nb_rise5      log((their GLM in t-4..t + 1) / (their GLM in t-9..t-5 + 1))  (is the neighbourhood intensifying?)
  nb_new10      objects born in the last 10 min within 30 km (new cells growing nearby)
  nb_dist       distance to the nearest other object (km)
  nb_big_dist   distance to the nearest object with more flashes in its window (km, 99 if none)
Output models/cache/jumps/surge/env_neigh.parquet.
Run: python -P models/jumps/env_neigh.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import detect as D
import relampago_era5 as E5

MIN = 60_000_000_000
OUT = D.CACHE / 'surge' / 'env_neigh.parquet'
R_KM = 30


def main():
    G = D.glm_objects()[['cell', 'time_ns', 'n_win', 'glm_1m', 'cx', 'cy', 'new']].reset_index(drop=True)
    born = G.groupby('cell').time_ns.transform('min')
    G['age'] = (G.time_ns - born) // MIN
    # per object GLM in t-4..t and t-9..t-5
    L = G.set_index(['cell', 'time_ns']).glm_1m
    def wsum(a, b):
        s = np.zeros(len(G))
        for k in range(a, b + 1):
            s += np.nan_to_num(L.reindex(pd.MultiIndex.from_arrays([G.cell, G.time_ns - k * MIN])).to_numpy())
        return s
    G['g_last5'] = wsum(0, 4); G['g_prev5'] = wsum(5, 9)
    out = np.full((len(G), 6), np.nan)
    for t, idx in G.groupby('time_ns').indices.items():
        g = G.iloc[idx]; xy = g[['cx', 'cy']].to_numpy(); tr = cKDTree(xy)
        nw = g.n_win.to_numpy(); l5 = g.g_last5.to_numpy(); p5 = g.g_prev5.to_numpy(); young = (g.age.to_numpy() <= 10)
        for j, nbrs in enumerate(tr.query_ball_point(xy, R_KM)):
            o = [k for k in nbrs if k != j]
            d = np.hypot(xy[:, 0] - xy[j, 0], xy[:, 1] - xy[j, 1]); d[j] = np.inf
            bigger = nw > nw[j]
            out[idx[j]] = (len(o), nw[o].sum() if o else 0, np.log((l5[o].sum() + 1) / (p5[o].sum() + 1)) if o else 0,
                           young[o].sum() if o else 0, min(d.min(), 99), min(d[bigger].min(), 99) if bigger.any() else 99)
    N = pd.DataFrame(out, columns=['nb_n', 'nb_glm10', 'nb_rise5', 'nb_new10', 'nb_dist', 'nb_big_dist'])
    env = E5.object_env(G[['time_ns', 'cx', 'cy']])
    A = pd.concat([G[['cell', 'time_ns']], env.reset_index(drop=True), N], axis=1)
    A.to_parquet(OUT)
    print(f'saved {OUT}: {len(A)} rows')
    print(A.drop(columns=['cell', 'time_ns']).describe().T[['mean', '50%', 'max']].round(2).to_string())


if __name__ == '__main__':
    main()

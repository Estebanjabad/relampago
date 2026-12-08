"""Extra per-object inputs for tests: ABI cold-cloud hints, ERA5 environment, LMA flash altitude (target only).
All rows follow data/objects.parquet."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault('RELAMPAGO_RAW_ABI', str(Path.home() / 'relampago_p10_work' / 'raw' / 'abi'))
from relampago import abi as A, config as C  # noqa: E402

MIN = 60_000_000_000
HOME = Path.home()
HINTS = ['h_cold50', 'h_cold60', 'h_mintb', 'h_cold50_lag30', 'h_cold_per_glm']
ENV = ['e_cape', 'e_shear06', 'e_rh75', 'e_h0', 'e_hm10', 'e_hm40', 'e_lcl_agl', 'e_warm_depth', 'e_mixed_depth', 'e_el',
       'e_el_over_m40', 'e_ztop_est', 'e_top_over_m40']


def positions(O):
    pos = pd.read_parquet(HOME / 'models' / 'cache' / 'paper_link6' / 'objects.parquet', columns=['time_ns', 'obj', 'cx', 'cy'])
    P = O[['time_ns', 'obj']].merge(pos, on=['time_ns', 'obj'], how='left'); assert P.cx.notna().all()
    return P.cx.to_numpy(), P.cy.to_numpy()


def abi_hints(O, cx, cy, R=30.0):
    c13, _ = A.load_caches(); st = c13['times']
    centers = -C.RADIUS_KM + (np.arange(C.NB) + 0.5) * C.BASE_CELL_KM
    CY, CX = (a.ravel() for a in np.meshgrid(centers, centers, indexing='ij'))
    n50, n60 = (c13[k].reshape(len(st), -1).astype(float) for k in ('n_le_50', 'n_le_60'))
    mtb = c13['min_tb'].reshape(len(st), -1).astype(float)

    def scan_of(t):
        p = np.searchsorted(st, t, side='right') - 1
        return np.clip(p, 0, None), (p >= 0) & ((t - st[np.clip(p, 0, None)]) / MIN <= C.MAX_ABI_AGE_MIN)

    t = O.time_ns.to_numpy() + MIN; p, ok = scan_of(t); pl, okl = scan_of(t - 30 * MIN)
    out = np.full((len(O), 4), np.nan)
    fp = (cx[:, None] - CX) ** 2 + (cy[:, None] - CY) ** 2 <= R * R
    for col, (pp, oo, arr, red) in enumerate([(p, ok, n50, 'sum'), (p, ok, n60, 'sum'), (p, ok, mtb, 'min'), (pl, okl, n50, 'sum')]):
        for k in np.unique(pp[oo]):
            rows = np.flatnonzero(oo & (pp == k)); v = arr[k]
            out[rows, col] = (np.log1p((fp[rows] * v).sum(1)) if red == 'sum'
                              else np.where(fp[rows] & np.isfinite(v), v, np.inf).min(1))
    out[~np.isfinite(out)] = np.nan
    H = pd.DataFrame(out, columns=HINTS[:4], index=O.index)
    H['h_cold_per_glm'] = H.h_cold50 - O.log_glm_10m
    return H


def era5_env(O, cx, cy, mintb):
    import xarray as xr
    d = xr.open_dataset(HOME / 'results_era5' / 'env_grid.nc')
    lat = C.CENTER_LAT + cy / C.KM_PER_DEG; lon = C.CENTER_LON + cx / (C.KM_PER_DEG * np.cos(np.radians(C.CENTER_LAT)))
    t = pd.to_datetime(O.time_ns.to_numpy(), utc=True).tz_convert(None).round('1h').to_numpy()
    sel = dict(valid_time=xr.DataArray(t, dims='r'), latitude=xr.DataArray(lat, dims='r'), longitude=xr.DataArray(lon, dims='r'))
    E = pd.DataFrame({'e_' + v: d[v].sel(**sel, method='nearest').to_numpy() for v in
                      ('cape', 'shear06', 'rh75', 'h0', 'hm10', 'hm40', 'lcl_agl', 'warm_depth', 'mixed_depth', 'el', 'el_over_m40')},
                     index=O.index)
    # cloud-top height from ABI's coldest top: above the -40 C level at ~7 K/km, between levels linearly
    tb = np.asarray(mintb, float)
    z = np.where(tb <= -40, E.e_hm40 + (-40 - tb) / 7.0,
                 np.where(tb <= -10, E.e_hm10 + (E.e_hm40 - E.e_hm10) * (-10 - tb) / 30, E.e_h0 + (E.e_hm10 - E.e_h0) * (-tb) / 10))
    E['e_ztop_est'] = z; E['e_top_over_m40'] = z - E.e_hm40
    return E


def lma_altitude(O):
    """median LMA flash altitude (km) and LMA count per (minute, object): a TARGET, never an input"""
    L = pd.read_parquet(HOME / 'data_clean' / 'lma_clean.parquet', columns=['time', 'ctr_alt'])
    a = pd.read_parquet(HOME / 'models' / 'cache' / 'paper_link6' / 'lma_obj.parquet', columns=['time', 'obj'])
    assert (L.time.values == a.time.values).all()
    L['obj'] = a.obj.to_numpy(); L = L[L.obj >= 0]
    L['time_ns'] = L.time.astype('int64') // MIN * MIN
    g = L.groupby(['time_ns', 'obj']).ctr_alt.agg(['median', 'size'])
    J = O[['time_ns', 'obj']].join(g, on=['time_ns', 'obj'])
    alt = J['median'].to_numpy(); alt = alt / 1000 if np.nanmedian(alt) > 100 else alt
    return alt, J['size'].fillna(0).to_numpy()

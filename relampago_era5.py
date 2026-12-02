"""ERA5 storm environment per storm object (era5/sl_*.nc hourly, era5/pl_<var>_*.nc 3-hourly, 8 levels 925-200 hPa).

Per grid point and time (computed once, cached in results_era5/env_grid.nc):
  cape, cin (0 when missing), tcwv, blh, shear06 (|V500 - V10m|, m/s), lapse75 (700-500 hPa, K/km), rh75 (mean RH 700/600/500)
  h0, hm10, hm20, hm40   heights (km above sea level) of 0/-10/-20/-40 C, interpolated in the pressure-level profile
  lcl_agl (km, 125 m/K * (T2m - Td2m)), warm_depth = 0 C level - LCL (km), mixed_depth = hm40 - h0 (km)
  el    equilibrium level (km asl) of a surface parcel (theta-e conserved above the LCL, Bolton 1980); el_over_m40 = el - hm40
  ncape = cape / (el - LCL) (J/kg/km)
Per object-minute: values at the nearest grid point to the object centroid, from the latest ERA5 time at least 60 min
before the minute (sl hourly, pl 3-hourly), so nothing in the future is used.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import relampago_lib as R

ROOT = Path(__file__).resolve().parent
E5 = ROOT / 'era5'
CACHE = ROOT / 'results_era5' / 'env_grid.nc'
G = 9.80665
ENV = ['cape', 'cin', 'tcwv', 'blh', 'shear06', 'lapse75', 'rh75', 'h0', 'hm10', 'hm20', 'hm40', 'lcl_agl', 'warm_depth',
       'mixed_depth', 'el', 'el_over_m40', 'ncape']


def _es(tc):
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))            # hPa


def _theta_e(T, p, r, TL):
    """Bolton (1980) eq. 43. T, TL in K, p in hPa, r in kg/kg."""
    rg = r * 1000
    return T * (1000 / p) ** (0.2854 * (1 - 0.28e-3 * rg)) * np.exp((3.376 / TL - 0.00254) * rg * (1 + 0.81e-3 * rg))


def _iso_height(T, Z, target):
    """Height (km) where T crosses target (K) going up; T, Z: (..., level) ordered bottom->top."""
    above = T <= target
    k = np.argmax(above, axis=-1)
    k = np.clip(k, 1, T.shape[-1] - 1)
    t1 = np.take_along_axis(T, (k - 1)[..., None], -1)[..., 0]
    t2 = np.take_along_axis(T, k[..., None], -1)[..., 0]
    z1 = np.take_along_axis(Z, (k - 1)[..., None], -1)[..., 0]
    z2 = np.take_along_axis(Z, k[..., None], -1)[..., 0]
    return z1 + (z2 - z1) * (t1 - target) / np.where(t1 != t2, t1 - t2, np.nan)


def build_grid():
    sl = xr.open_mfdataset(sorted(str(p) for p in E5.glob('sl_*.nc')), combine='by_coords').drop_vars(['expver', 'number'], errors='ignore').load()
    pl = xr.merge([xr.open_mfdataset(sorted(str(p) for p in E5.glob(f'pl_{v}_*.nc')), combine='by_coords').drop_vars(['expver', 'number'], errors='ignore')
                   for v in ['temperature', 'specific_humidity', 'u_component_of_wind', 'v_component_of_wind', 'geopotential']]).load()
    pl = pl.sortby('pressure_level', ascending=False)                  # 925 (bottom) -> 200 (top)
    s = sl.sel(valid_time=pl.valid_time)                               # environment on the 3-hourly times
    P = pl.pressure_level.values
    T = pl.t.transpose('valid_time', 'latitude', 'longitude', 'pressure_level').values
    Q = pl.q.transpose('valid_time', 'latitude', 'longitude', 'pressure_level').values
    Z = pl.z.transpose('valid_time', 'latitude', 'longitude', 'pressure_level').values / G / 1000
    U = pl.u.transpose('valid_time', 'latitude', 'longitude', 'pressure_level').values
    V = pl.v.transpose('valid_time', 'latitude', 'longitude', 'pressure_level').values
    li = {p: i for i, p in enumerate(P)}
    out = {}
    out['cape'] = s.cape.values
    out['cin'] = np.nan_to_num(s.cin.values, nan=0.0)
    out['tcwv'] = s.tcwv.values
    out['blh'] = s.blh.values / 1000
    out['shear06'] = np.hypot(U[..., li[500]] - s.u10.values, V[..., li[500]] - s.v10.values)
    out['lapse75'] = (T[..., li[700]] - T[..., li[500]]) / (Z[..., li[500]] - Z[..., li[700]])
    rh = lambda lv: Q[..., li[lv]] * P[li[lv]] / (0.622 + 0.378 * Q[..., li[lv]]) / _es(T[..., li[lv]] - 273.15)
    out['rh75'] = np.clip((rh(700) + rh(600) + rh(500)) / 3, 0, 1.2)
    for name, tgt in [('h0', 273.15), ('hm10', 263.15), ('hm20', 253.15), ('hm40', 233.15)]:
        out[name] = _iso_height(T, Z, tgt)
    t2, d2, sp = s.t2m.values, s.d2m.values, s.sp.values / 100
    out['lcl_agl'] = 0.125 * (t2 - d2)
    sfc = out['h0'] - s.deg0l.values / 1000                         # surface height (km asl)
    out['warm_depth'] = s.deg0l.values / 1000 - out['lcl_agl']
    out['mixed_depth'] = out['hm40'] - out['h0']
    # surface parcel equilibrium level
    e = _es(d2 - 273.15)
    r0 = 0.622 * e / (sp - e)
    TL = 1 / (1 / (d2 - 56) + np.log(t2 / d2) / 800) + 56
    the = _theta_e(t2, sp, r0, TL)[..., None]
    lo, hi = np.full(T.shape, 180.0), np.full(T.shape, 330.0)
    Pb = np.broadcast_to(P, T.shape)
    for _ in range(40):                                             # parcel temperature on each level (saturated, same theta-e)
        mid = (lo + hi) / 2
        es = _es(mid - 273.15)
        rs = 0.622 * es / (Pb - es)
        f = _theta_e(mid, Pb, rs, mid) > the
        hi = np.where(f, mid, hi)
        lo = np.where(f, lo, mid)
    buoy = (lo + hi) / 2 - T * (1 + 0.61 * Q)                       # parcel minus (virtual) environment
    pos = buoy > 0
    has = pos.any(-1)
    ktop = T.shape[-1] - 1 - np.argmax(pos[..., ::-1], axis=-1)     # highest buoyant level
    kn = np.clip(ktop + 1, 0, T.shape[-1] - 1)
    b1 = np.take_along_axis(buoy, ktop[..., None], -1)[..., 0]
    b2 = np.take_along_axis(buoy, kn[..., None], -1)[..., 0]
    z1 = np.take_along_axis(Z, ktop[..., None], -1)[..., 0]
    z2 = np.take_along_axis(Z, kn[..., None], -1)[..., 0]
    el = np.where(kn > ktop, z1 + (z2 - z1) * b1 / np.where(b1 != b2, b1 - b2, np.nan), z1)
    out['el'] = np.where(has, el, sfc + out['lcl_agl'])
    out['el_over_m40'] = out['el'] - out['hm40']
    out['ncape'] = out['cape'] / np.clip(out['el'] - (sfc + out['lcl_agl']), 0.5, None)
    ds = xr.Dataset({k: (('valid_time', 'latitude', 'longitude'), v.astype('float32')) for k, v in out.items()},
                    coords={'valid_time': pl.valid_time, 'latitude': pl.latitude, 'longitude': pl.longitude})
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(CACHE)
    return ds


def load_grid():
    return xr.open_dataset(CACHE).load() if CACHE.exists() else build_grid()


def object_env(O, lag_min=60):
    """ERA5 environment at each object's centroid (cx, cy km from the LMA centre), latest grid time <= minute - lag."""
    ds = load_grid()
    tt = ds.valid_time.values.astype('datetime64[ns]').astype(np.int64)
    when = O.time_ns.to_numpy() - lag_min * 60_000_000_000
    ti = np.clip(np.searchsorted(tt, when, side='right') - 1, 0, len(tt) - 1)
    lat = R.CENTER_LAT + O.cy.to_numpy() / 111.19
    lon = R.CENTER_LON + O.cx.to_numpy() / (111.19 * np.cos(np.radians(R.CENTER_LAT)))
    la, lo = ds.latitude.values, ds.longitude.values
    yi = np.abs(la[None, :] - lat[:, None]).argmin(1)
    xi = np.abs(lo[None, :] - lon[:, None]).argmin(1)
    return pd.DataFrame({'env_' + k: ds[k].values[ti, yi, xi] for k in ENV}, index=O.index)

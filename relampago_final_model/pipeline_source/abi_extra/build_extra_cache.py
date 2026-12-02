"""Bin the extra ABI channels (scans/<time_ns>.npz) into the 5-km cells of results_gridded/abi_cell_cache.npz, using
each scan's C13 tb and parallax-shifted lats/lons from abi_tb_relampago_filled.nc (same binning as merge_abi.bin_scan).

Per scan and cell (40 x 40), for pixels inside the 100-km circle:
  n_px        pixels with C13 and all extra channels finite
  max_wvir    max of C08 - C13 (water vapour minus window IR; > 0 marks overshooting tops)
  n_wvir0     pixels with C08 - C13 > 0           n_wvirm2  pixels with C08 - C13 > -2
  n_cold      pixels with C13 <= -40 (ice tops)
  sum_d0713   sum over cold pixels of C07 - C13   (3.9 um: small ice / strong updrafts give larger values, by day)
  sum_d1114   sum over cold pixels of C11 - C14   (ice phase)
  sum_d1315   sum over cold pixels of C13 - C15   (split window: ~0 for thick tops, large for thin cirrus)
  min_c08     cell minimum of C08
-> results_gridded/abi_extra_cell_cache.npz (times = scan times of the main cache; NaN / 0 where a scan is missing)

python -P build_extra_cache.py
"""
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import relampago_lib as R  # noqa: E402
sys.path.insert(0, str(ROOT / 'models'))
from glm_from_l2 import haversine_km  # noqa: E402  (same centre; merge_abi.bin_scan uses the same circle test)

FIELDS = ['n_px', 'max_wvir', 'n_wvir0', 'n_wvirm2', 'n_cold', 'sum_d0713', 'sum_d1114', 'sum_d1315', 'min_c08']


def bin_extra(tb, lat, lon, ch):
    dy = (lat - R.CENTER_LAT) * R.KM_PER_DEG
    dx = (lon - R.CENTER_LON) * R.KM_PER_DEG * np.cos(np.radians(R.CENTER_LAT))
    v = np.isfinite(lat) & np.isfinite(lon) & (haversine_km(lat, lon) <= R.RADIUS_KM) & np.isfinite(tb)
    for c in ch.values():
        v &= np.isfinite(c)
    iy = np.clip(((dy[v] + R.RADIUS_KM) // R.BASE_CELL_KM).astype(int), 0, R.NB - 1)
    ix = np.clip(((dx[v] + R.RADIUS_KM) // R.BASE_CELL_KM).astype(int), 0, R.NB - 1)
    cell = iy * R.NB + ix; m = R.NB * R.NB
    t = tb[v].astype(float); c07, c08, c11, c14, c15 = (ch[k][v].astype(float) for k in ('C07', 'C08', 'C11', 'C14', 'C15'))
    wv = c08 - t; cold = t <= -40
    out = {'n_px': np.bincount(cell, minlength=m).astype(float)}
    mx = np.full(m, -np.inf); np.maximum.at(mx, cell, wv); mx[out['n_px'] == 0] = np.nan; out['max_wvir'] = mx
    mn = np.full(m, np.inf); np.minimum.at(mn, cell, c08); mn[out['n_px'] == 0] = np.nan; out['min_c08'] = mn
    out['n_wvir0'] = np.bincount(cell[wv > 0], minlength=m).astype(float)
    out['n_wvirm2'] = np.bincount(cell[wv > -2], minlength=m).astype(float)
    out['n_cold'] = np.bincount(cell[cold], minlength=m).astype(float)
    out['sum_d0713'] = np.bincount(cell[cold], weights=(c07 - t)[cold], minlength=m)
    out['sum_d1114'] = np.bincount(cell[cold], weights=(c11 - c14)[cold], minlength=m)
    out['sum_d1315'] = np.bincount(cell[cold], weights=(t - c15)[cold], minlength=m)
    return {k: v.reshape(R.NB, R.NB).astype(np.float32) for k, v in out.items()}


def main():
    z = np.load(ROOT / 'results_gridded' / 'abi_cell_cache.npz')
    times = z['times']
    d = nc.Dataset(ROOT / 'abi_tb_relampago_filled.nc')
    nct = (pd.Timestamp('2000-01-01T11:43:21') + pd.to_timedelta(d['time'][:].astype('int64'), unit='ns')).tz_localize('UTC').asi8
    nc_pos = {t: i for i, t in enumerate(nct)}
    out = {k: np.full((len(times), R.NB, R.NB), np.nan if k in ('max_wvir', 'min_c08') else 0, np.float32) for k in FIELDS}
    have = np.zeros(len(times), bool); n_missing_nc = 0
    for i, t in enumerate(times):
        p = HERE / 'scans' / f'{t}.npz'
        if not p.exists():
            continue
        if t not in nc_pos:
            n_missing_nc += 1; continue
        j = nc_pos[t]
        s = np.load(p)
        ch = {c: s[c].astype(np.float32) for c in ('C07', 'C08', 'C11', 'C14', 'C15')}
        if all(np.isnan(v).all() for v in ch.values()):
            continue
        r = bin_extra(d['tb'][j].astype(np.float32), d['lats'][j], d['lons'][j], ch)
        for k in FIELDS:
            out[k][i] = r[k]
        have[i] = True
        if i % 500 == 0:
            print(i, len(times), flush=True)
    np.savez_compressed(ROOT / 'results_gridded' / 'abi_extra_cell_cache.npz', times=times, have=have, **out)
    print(f'extra-channel cache: {have.sum()} of {len(times)} scans (scan time not in the .nc: {n_missing_nc})')


if __name__ == '__main__':
    main()

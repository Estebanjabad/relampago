"""Merge processed scans (scans/*.npz) into a copy of the ABI file and into the 5-km cell cache.

python -P merge_abi.py
  -> <project root>/abi_tb_relampago_filled.nc   (original + new scans, time-sorted, same variables/encoding)
  -> results_gridded/abi_cell_cache.npz        (new scans appended; previous cache kept as abi_cell_cache_before_fill.npz)
The original abi_tb_relampago_con_enero26.nc is not modified.
"""
import json
import shutil
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / 'abi_tb_relampago_con_enero26.nc'
DST = ROOT / 'abi_tb_relampago_filled.nc'
CACHE = ROOT / 'results_gridded' / 'abi_cell_cache.npz'

# --- 5-km binning, copied from RELAMPAGO_Tweedie_gridded.ipynb so the cache stays consistent ---
CENTER_LAT, CENTER_LON, RADIUS_KM, BASE_CELL_KM = -31.7, -64.1, 100.0, 5.0
COLD_C = (-40, -50, -60)
KM_PER_DEG = 6371.0 * np.pi / 180
NB = int(round(2 * RADIUS_KM / BASE_CELL_KM))
FIELDS = ['min_tb', 'sum_tb', 'n_valid'] + [f'n_le_{abs(c)}' for c in COLD_C]
DTYPES = {'min_tb': np.float32, 'sum_tb': np.float32, 'n_valid': np.int16, **{f'n_le_{abs(c)}': np.int16 for c in COLD_C}}


def haversine_km(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    lat0, lon0 = np.radians(CENTER_LAT), np.radians(CENTER_LON)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bin_scan(tb, lat, lon):
    dy = (lat - CENTER_LAT) * KM_PER_DEG
    dx = (lon - CENTER_LON) * KM_PER_DEG * np.cos(np.radians(CENTER_LAT))
    valid = np.isfinite(lat) & np.isfinite(lon) & (haversine_km(lat, lon) <= RADIUS_KM) & np.isfinite(tb)
    iy = np.clip(((dy[valid] + RADIUS_KM) // BASE_CELL_KM).astype(int), 0, NB - 1)
    ix = np.clip(((dx[valid] + RADIUS_KM) // BASE_CELL_KM).astype(int), 0, NB - 1)
    cell, t, m = iy * NB + ix, tb[valid].astype(np.float64), NB * NB
    out = {'n_valid': np.bincount(cell, minlength=m), 'sum_tb': np.bincount(cell, weights=t, minlength=m)}
    mn = np.full(m, np.inf)
    np.minimum.at(mn, cell, t)
    mn[out['n_valid'] == 0] = np.nan
    out['min_tb'] = mn
    for c in COLD_C:
        out[f'n_le_{abs(c)}'] = np.bincount(cell[t <= c], minlength=m)
    return {k: v.reshape(NB, NB) for k, v in out.items()}


def load_new():
    files = sorted(p for p in (HERE / 'scans').glob('*.npz') if not p.name.endswith('.partial.npz'))
    return [(int(np.load(p)['time_ns']), p) for p in files]


def check_cache_reproduces(src, z):
    """Re-bin a few original scans and compare with the cache, to prove the binning code is the one used."""
    times = pd.Timestamp('2000-01-01T11:43:21') + pd.to_timedelta(src['time'][:].astype('int64'), unit='ns')
    tns = pd.DatetimeIndex(times).tz_localize('UTC').asi8
    pos = {t: i for i, t in enumerate(z['times'])}
    idx = [i for i in np.linspace(0, len(tns) - 1, 40).astype(int) if tns[i] in pos][:8]
    worst = 0.0
    for i in idx:
        r = bin_scan(src['tb'][i].astype(np.float32), src['lats'][i], src['lons'][i])
        j = pos[tns[i]]
        for f in FIELDS:
            a, b = r[f].astype(DTYPES[f]), z[f][j]
            worst = max(worst, float(np.nanmax(np.abs(a.astype(float) - b.astype(float)))))
    print(f'cache re-binning check on {len(idx)} original scans: max abs difference {worst:.4g}')
    return worst


def main():
    new = load_new()
    src = nc.Dataset(SRC)
    src.set_auto_mask(False)
    z = dict(np.load(CACHE, allow_pickle=False))
    if check_cache_reproduces(src, z) > 1e-3:
        sys.exit('cache binning does not reproduce the existing cache; stopping')
    old_ns = (pd.Timestamp('2000-01-01T11:43:21') + pd.to_timedelta(src['time'][:].astype('int64'), unit='ns')).asi8
    have = set(old_ns.tolist())
    new = [(t, p) for t, p in new if t not in have]
    print(f'{len(new)} new scans to add to {len(old_ns)} existing')
    # ---- cache ----
    bak = CACHE.with_name('abi_cell_cache_before_fill.npz')
    if not bak.exists():
        shutil.copy2(CACHE, bak)
    in_cache = set(z['times'].tolist())
    add = {f: [] for f in FIELDS}
    add_t = []
    for t, p in new:
        t_utc = pd.Timestamp(t).tz_localize('UTC').value
        if t_utc in in_cache:
            continue
        s = np.load(p)
        r = bin_scan(s['tb'], s['lats'], s['lons'])
        for f in FIELDS:
            add[f].append(r[f].astype(DTYPES[f]))
        add_t.append(t_utc)
    if add_t:
        merged = {'times': np.concatenate([z['times'], np.asarray(add_t, np.int64)])}
        for f in FIELDS:
            merged[f] = np.concatenate([z[f], np.stack(add[f])])
        o = np.argsort(merged['times'], kind='stable')
        np.savez_compressed(CACHE, signature=z['signature'], **{k: v[o] for k, v in merged.items()})
    print(f'cache: +{len(add_t)} scans -> {len(z["times"]) + len(add_t)}')
    # ---- merged NetCDF ----
    rows = [(t, 'old', i) for i, t in enumerate(old_ns)] + [(t, 'new', p) for t, p in new]
    rows.sort(key=lambda r: r[0])
    tmp = DST.with_suffix('.nc.partial')
    with nc.Dataset(tmp, 'w', format='NETCDF4') as out:
        out.createDimension('time', None)
        out.createDimension('y', 400)
        out.createDimension('x', 400)
        out.setncatts({k: src.getncattr(k) for k in src.ncattrs()})
        out.setncattr('fill_note', 'scans missing from abi_tb_relampago_con_enero26.nc added by abi_fill/fill_abi.py with the '
                                   'datosABI.ipynb processing (L1b before 2019-02, L2 CMIPF after); see abi_fill/')
        tv = out.createVariable('time', 'i8', ('time',))
        tv.setncatts({k: src['time'].getncattr(k) for k in src['time'].ncattrs()})
        V = {n: out.createVariable(n, src[n].dtype, ('time', 'y', 'x'), zlib=True, complevel=2, chunksizes=(1, 400, 400))
             for n in ('tb', 'lats', 'lons')}
        origin = pd.Timestamp('2000-01-01T11:43:21').value
        cur = {}

        def block(n, i):
            # the source is chunked over hundreds of scans: read one whole chunk at a time and keep it
            c = src[n].chunking()[0]
            b = i // c
            if cur.get(n, (None,))[0] != b:
                cur[n] = (b, src[n][b * c:(b + 1) * c])
            return cur[n][1][i - b * c]
        for k, (t, kind, ref) in enumerate(rows):
            tv[k] = t - origin
            if kind == 'old':
                for n in V:
                    V[n][k] = block(n, ref)
            else:
                s = np.load(ref)
                for n in V:
                    V[n][k] = s[n]
            if k % 250 == 0:
                print(f'writing {k}/{len(rows)}', flush=True)
    tmp.replace(DST)
    print(f'wrote {DST} with {len(rows)} scans')
    json.dump({'added': len(new), 'total': len(rows)}, open(HERE / 'merge_report.json', 'w'))


if __name__ == '__main__':
    main()

"""Radar quantities of every radar reference cell (radar_cells.py) at every volume: does updraft growth show on radar?

Per full volume, gates go to 1-km columns (as radar_cells.z10_grid); per cell, over the cell grown by 3 km
(skimage expand_labels: updraft columns often sit on the flank of the 35-dBZ core):
  zdrcol_km3   volume of ZDR >= 1 dB, Z >= 20 dBZ, rhoHV >= 0.9, at least 0.5 km above the 0 C level (updraft column)
  kdpcol_km3   volume of KDP >= 0.75 deg/km above the 0 C level
  vol35_m10_km3, vol40_m10_km3   volume with Z >= 35 / 40 dBZ above the -10 C level (graupel / hail)
  vol30_m40_km3   volume with Z >= 30 dBZ above the -40 C level (deep ice)
  ice_mass_kg   precipitation-ice mass between 0 and -40 C (relampago_radar formula)
  top30_km, top40_km   highest gate with Z >= 30 / 40 dBZ
  zmax_m10     max Z above -10 C
Gate volume = range step x (r x 1 deg)^2 (relampago_radar).
Output models/cache/jumps/radar/cell_props.parquet (time_ns, seg, cell, ...).
Run: python -P models/jumps/radar_props.py
"""
import os
import sys
import tarfile
import tempfile
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import netCDF4 as nc
import numpy as np
import pandas as pd
from skimage.segmentation import expand_labels

import relampago_lib as R
import relampago_radar as RR
import radar_cells as RC

OUT = RC.OUT
NPROC = int(os.environ.get('NPROC', 64))
GROW_KM = 3
SUMS = ['zdrcol_km3', 'kdpcol_km3', 'vol35_m10_km3', 'vol40_m10_km3', 'vol30_m40_km3', 'ice_mass_kg']
MAXS = ['top30_km', 'top40_km', 'zmax_m10']
ERA = {}


def volume_props(path, labs_by_time):
    d = nc.Dataset(path)
    if len(d.dimensions['sweep']) < 10 or not any(v in d.variables for v in ('DBZH', 'TH')):
        d.close(); return None
    tt = nc.num2date(d['time'][[0, -1]], d['time'].units, only_use_cftime_datetimes=False)
    t0, t1 = (pd.Timestamp(v).tz_localize('UTC') for v in tt)
    tmid = t0 + (t1 - t0) / 2
    lab = labs_by_time.get(tmid.value)
    if lab is None or lab.max() == 0:
        d.close(); return None
    rlat, rlon, ralt = float(d['latitude'][...]), float(d['longitude'][...]), float(d['altitude'][...]) / 1000
    rng = d['range'][:].astype(float) / 1000
    el = np.radians(d['elevation'][:].astype(float))[:, None]
    az = np.radians(d['azimuth'][:].astype(float))[:, None]
    shape = (len(d.dimensions['time']), len(d.dimensions['range']))
    get = lambda *names: next((np.ma.filled(d[v][:].astype('float32'), np.nan) for v in names if v in d.variables),
                              np.full(shape, np.nan, 'float32'))
    Z, ZDR, KDP, RHO = get('DBZH', 'TH'), get('ZDR', 'TDR'), get('KDP'), get('RHOHV')
    d.close()
    r = rng[None, :]
    h = np.sqrt(r ** 2 + RR.KE_RE ** 2 + 2 * r * RR.KE_RE * np.sin(el)) - RR.KE_RE + ralt
    s = RR.KE_RE * np.arcsin(r * np.cos(el) / (RR.KE_RE + h - ralt))
    x = s * np.sin(az) + (rlon - R.CENTER_LON) * RR.KM_PER_DEG * np.cos(np.radians(R.CENTER_LAT))
    y = s * np.cos(az) + (rlat - R.CENTER_LAT) * RR.KM_PER_DEG
    vol = (rng[1] - rng[0]) * (r * RR.BEAM) ** 2 * np.ones_like(h)
    h0, h10, _, h40 = RR._iso_heights(tmid, ERA['sl'])
    ok = np.isfinite(Z) & (Z >= 5) & (np.nan_to_num(RHO, nan=1.0) >= 0.7)
    ix = ((x + RC.HALF) // RC.GRID_KM).astype(int); iy = ((y + RC.HALF) // RC.GRID_KM).astype(int)
    ok &= (ix >= 0) & (ix < RC.NG) & (iy >= 0) & (iy < RC.NG)
    big = expand_labels(lab, GROW_KM)
    seg = np.where(ok, big[np.clip(ix, 0, RC.NG - 1), np.clip(iy, 0, RC.NG - 1)], 0)
    ok &= seg > 0
    n = lab.max() + 1
    mass = 1000 * np.pi * 917 * (4e6) ** (3 / 7) * (5.28e-18 * 10 ** (Z / 10) / 720) ** (4 / 7)
    def acc(mask, w):
        m = ok & mask
        return np.bincount(seg[m], weights=w[m], minlength=n)
    out = {'zdrcol_km3': acc((h >= h0 + 0.5) & (Z >= 20) & (np.nan_to_num(RHO) >= 0.9) & (np.nan_to_num(ZDR, nan=-9) >= 1), vol),
           'kdpcol_km3': acc((h >= h0) & (np.nan_to_num(KDP, nan=-9) >= 0.75), vol),
           'vol35_m10_km3': acc((h >= h10) & (Z >= 35), vol), 'vol40_m10_km3': acc((h >= h10) & (Z >= 40), vol),
           'vol30_m40_km3': acc((h >= h40) & (Z >= 30), vol),
           'ice_mass_kg': acc((h >= h0) & (h <= h40), mass * vol * 1e6)}
    for name, m, val in (('top30_km', Z >= 30, h), ('top40_km', Z >= 40, h), ('zmax_m10', h >= h10, Z)):
        a = np.full(n, np.nan); sel = ok & m
        np.fmax.at(a, seg[sel], val[sel]); out[name] = a
    df = pd.DataFrame(out).iloc[1:]
    df['seg'] = np.arange(1, n); df['time_ns'] = tmid.value
    df['h0_km'], df['h10_km'] = h0, h10
    return df


def do_hour(args):
    tf, npz = args
    if not npz.exists():
        return None
    z = np.load(npz)
    labs = dict(zip(z['times'].tolist(), z['labels']))
    rows = []
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(tf) as t:
        for mem in t.getmembers():
            if not (mem.isfile() and mem.name.endswith('_SUR.nc') and '/' not in mem.name):
                continue
            t.extract(mem, tmp, filter='data')
            try:
                df = volume_props(Path(tmp) / mem.name, labs)
            except Exception as e:
                print('  skip', mem.name, repr(e)[:80], flush=True); df = None
            (Path(tmp) / mem.name).unlink(missing_ok=True)
            if df is not None:
                rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else None


def main():
    ERA['sl'] = RR.load_era5_freezing_level()
    tars = sorted(RC.SMALL.glob('rma1_small_*.tar'))
    args = [(tf, RC.OUTG / (tf.stem.replace('rma1_small_', '') + '.npz')) for tf in tars]
    with Pool(NPROC) as pool:
        res = pool.map(do_hour, args, chunksize=1)
    P = pd.concat([r for r in res if r is not None], ignore_index=True)
    C = pd.read_parquet(OUT / 'cells.parquet')[['time_ns', 'seg', 'cell']]
    P = P.merge(C, on=['time_ns', 'seg'], how='inner')
    P.to_parquet(OUT / 'cell_props.parquet')
    print(f'{len(P)} cell-volumes with radar properties (cells.parquet has {len(C)})')
    print(P[SUMS + MAXS].quantile([.5, .9, 1]).T.round(2).to_string())


if __name__ == '__main__':
    main()

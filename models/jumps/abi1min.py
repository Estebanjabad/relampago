"""GOES-16 1-minute mesoscale-sector C13 (10.3 um) brightness temperature on the 1-km LMA-domain grid of the radar cells.

Hours: those where an M1/M2 sector covered >= 90% of the LMA domain (goes_meso_check.py). Every C13 file of that sector
and hour is downloaded from the public AWS bucket (noaa-goes16, ABI-L1b-RadM) to ~/abi_meso1min/raw/, converted to Tb
(Planck coefficients in the file), navigated with the GOES fixed-grid formulas, parallax-shifted as the main ABI
pipeline does (abi_fill/abi_process.parallax: 16 km if Tb < -60 C, 12 km if -60..-40 C, else 0), and put on the
200 x 200 1-km grid (radar_cells: x, y in km from the LMA centre, index [ix, iy]) by nearest pixel within 2 km.
Output ~/abi_meso1min/grid/<YYYYMMDD_HH>.npz: times (scan start, ns), tb (uint8, (Tb_C + 100) * 2, 0 = missing).
Run: python -P models/jumps/abi1min.py
"""
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import relampago_objects as RO
import radar_cells as RC

B = 'https://noaa-goes16.s3.amazonaws.com'
BASE = ROOT / 'abi_meso1min'
RAW, GRID = BASE / 'raw', BASE / 'grid'
NPROC = int(os.environ.get('NPROC', 48))
GX = -RC.HALF + (np.arange(RC.NG) + 0.5) * RC.GRID_KM
CENTERS = np.column_stack([np.repeat(GX, RC.NG), np.tile(GX, RC.NG)])     # [ix, iy] order, flattened


def list_keys(t, sector):
    keys = []
    for mode in ('M3', 'M6'):
        pre = f'ABI-L1b-RadM/{t:%Y}/{t.dayofyear:03d}/{t:%H}/OR_ABI-L1b-Rad{sector}-{mode}C13'
        for k in range(5):
            try:
                x = urllib.request.urlopen(f'{B}/?list-type=2&prefix={pre}&max-keys=500', timeout=60).read().decode()
                keys += re.findall(r'<Key>([^<]*)</Key>', x); break
            except Exception:
                time.sleep(2 + 3 * k)
    return keys


def fetch(key):
    dest = RAW / Path(key).name
    if dest.exists() and dest.stat().st_size > 10000:
        return dest
    for k in range(6):
        try:
            tmp = dest.with_suffix('.part')
            urllib.request.urlretrieve(f'{B}/{key}', tmp); tmp.rename(dest)
            return dest
        except Exception:
            time.sleep(2 + 3 * k)
    return None


def tb_latlon(path):
    d = nc.Dataset(path)
    p = d['goes_imager_projection']
    req, rpol, hh, lon0 = p.semi_major_axis, p.semi_minor_axis, p.perspective_point_height, p.longitude_of_projection_origin
    x = d['x'][:].astype(np.float64); y = d['y'][:].astype(np.float64)
    L = np.ma.filled(d['Rad'][:].astype(np.float64), np.nan)
    fk1, fk2, bc1, bc2 = (float(d[v][...]) for v in ('planck_fk1', 'planck_fk2', 'planck_bc1', 'planck_bc2'))
    t0 = pd.Timestamp(d.time_coverage_start)
    d.close()
    with np.errstate(invalid='ignore', divide='ignore'):
        tb = (fk2 / np.log(fk1 / L + 1) - bc1) / bc2 - 273.15
    X, Y = np.meshgrid(x, y)
    H = hh + req
    a = np.sin(X) ** 2 + np.cos(X) ** 2 * (np.cos(Y) ** 2 + (req / rpol) ** 2 * np.sin(Y) ** 2)
    b = -2 * H * np.cos(X) * np.cos(Y)
    c = H ** 2 - req ** 2
    with np.errstate(invalid='ignore'):
        rs = (-b - np.sqrt(b ** 2 - 4 * a * c)) / (2 * a)
    sx, sy, sz = rs * np.cos(X) * np.cos(Y), -rs * np.sin(X), rs * np.cos(X) * np.sin(Y)
    lat = np.degrees(np.arctan((req / rpol) ** 2 * sz / np.sqrt((H - sx) ** 2 + sy ** 2)))
    lon = lon0 - np.degrees(np.arctan(sy / (H - sx)))
    return t0, tb, lat, lon


def parallax(lat, lon, tb):
    h = np.zeros_like(tb)
    h[tb < -60] = 16.0
    h[(tb >= -60) & (tb < -40)] = 12.0
    lr, lo = np.radians(lat), np.radians(lon)
    return (np.degrees(lr - (h / 6371.0) * np.tan(lr)), np.degrees(lo - (h / 6371.0) * np.sin(lo - np.radians(-75.2))))


def grid_file(path):
    t0, tb, lat, lon = tb_latlon(path)
    lat, lon = parallax(lat, lon, tb)
    x, y = RO._xy(lat, lon)
    ok = np.isfinite(tb) & np.isfinite(x) & (np.abs(x) < RC.HALF + 5) & (np.abs(y) < RC.HALF + 5)
    out = np.zeros(RC.NG * RC.NG, np.uint8)
    if ok.sum() > 100:
        d, j = cKDTree(np.column_stack([x[ok], y[ok]])).query(CENTERS, distance_upper_bound=2.0)
        hit = np.isfinite(d)
        out[hit] = np.clip(np.round((tb[ok][j[hit]] + 100) * 2), 1, 255).astype(np.uint8)
    return t0, out.reshape(RC.NG, RC.NG)


def do_hour(args):
    hour, files = args
    dest = GRID / f'{hour:%Y%m%d_%H}.npz'
    if dest.exists():
        return dest
    ts, gs = [], []
    for f in files:
        try:
            t, g = grid_file(f)
        except Exception as e:
            print('  bad', f.name, repr(e)[:80], flush=True); continue
        ts.append(t.value); gs.append(g)
    if ts:
        o = np.argsort(ts)
        np.savez_compressed(dest, times=np.array(ts, np.int64)[o], tb=np.stack(gs)[o])
    return dest


def main():
    RAW.mkdir(parents=True, exist_ok=True); GRID.mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(ROOT / 'models' / 'cache' / 'jumps' / 'goes_meso_coverage.csv', parse_dates=['hour'])
    D = D[D.domain_frac >= 0.9].sort_values(['hour', 'domain_frac']).groupby('hour').tail(1)
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        keys = list(ex.map(lambda r: list_keys(r[0], r[1]), zip(D.hour, D.sector)))
    allk = [k for ks in keys for k in ks]
    print(f'{len(D)} hours, {len(allk)} files to fetch ({time.time() - t0:.0f} s listing)', flush=True)
    with ThreadPoolExecutor(32) as ex:
        paths = list(ex.map(fetch, allk))
    got = dict(zip(allk, paths))
    print(f'downloaded {sum(p is not None for p in paths)} files, {time.time() - t0:.0f} s', flush=True)
    jobs = [(h, [got[k] for k in ks if got.get(k) is not None]) for h, ks in zip(D.hour, keys)]
    with Pool(NPROC) as pool:
        out = pool.map(do_hour, jobs, chunksize=1)
    n = sum(len(np.load(f)['times']) for f in out if f.exists())
    print(f'gridded {n} scans in {len(out)} hours, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()

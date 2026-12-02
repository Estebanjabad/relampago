"""Reference storm cells from the RMA1 radar (Dec 2018 - Mar 2019), on a 1-km grid, tracked between volumes.

Field per full volume scan (reduced tars rma1/small/, as relampago_radar.py reads them): Z10 = maximum reflectivity
(dBZ) of the gates at or above the -10 C level in each 1-km column (Schultz et al. 2009 tracked cells with 35 dBZ at
-10 C). Gates are put in the column of their centre; empty pixels take the max of their 3x3 neighbours (far-range gaps).
Time stamp = middle of the volume scan.
Cells: Z10 >= 35 dBZ (after 1-km Gaussian smoothing), split by watershed at reflectivity maxima standing >= 3 dB above
their surroundings (h-maxima; a 35-dBZ region without one gets its own maximum); cells < 4 km2 are dropped. 3 dB (not 5) chosen by eye on 2019-01-25 20 UTC: splits the MCS along its 50-dBZ cores, 2 dB gives the same cells.
Tracking: the previous volume's cells are shifted by the storm motion (grid_jumps.storm_motion, causal GLM estimate)
times the time step, then each current cell takes the id of the previous cell it overlaps most (one-to-one, largest
overlap first; same split/merge convention as track.py: merged = a second previous cell gives >= 20% of the overlap).
Volumes more than 15 min apart start new tracks.
Outputs results_radar/cells1km/<hour>.npz (times, labels int32 [nvol, 200, 200], z10 uint8 [dBZ+32]*2),
models/cache/jumps/radar/cells.parquet (one row per cell and volume).
Run: python -P models/jumps/radar_cells.py
"""
import os
import sys
import tarfile
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

import relampago_lib as R
import relampago_radar as RR

MIN = 60_000_000_000
GRID_KM, HALF = 1.0, 100.0
NG = int(2 * HALF / GRID_KM)
THR, H_DB, MIN_AREA = 35.0, 3.0, 4
SMALL = ROOT / 'rma1' / 'small'
OUTG = ROOT / 'results_radar' / 'cells1km'
OUT = ROOT / 'models' / 'cache' / 'jumps' / 'radar'
NPROC = int(os.environ.get('NPROC', 64))
ERA = {}


def z10_grid(path):
    d = nc.Dataset(path)
    if len(d.dimensions['sweep']) < 10 or not any(v in d.variables for v in ('DBZH', 'TH')):
        d.close(); return None
    tt = nc.num2date(d['time'][[0, -1]], d['time'].units, only_use_cftime_datetimes=False)
    t0, t1 = (pd.Timestamp(v).tz_localize('UTC') for v in tt)
    tmid = t0 + (t1 - t0) / 2
    rlat, rlon, ralt = float(d['latitude'][...]), float(d['longitude'][...]), float(d['altitude'][...]) / 1000
    rng = d['range'][:].astype(float) / 1000
    el = np.radians(d['elevation'][:].astype(float))[:, None]
    az = np.radians(d['azimuth'][:].astype(float))[:, None]
    Z = np.ma.filled(d['DBZH' if 'DBZH' in d.variables else 'TH'][:].astype('float32'), np.nan)
    RHO = np.ma.filled(d['RHOHV'][:].astype('float32'), np.nan) if 'RHOHV' in d.variables else np.ones_like(Z)
    d.close()
    r = rng[None, :]
    h = np.sqrt(r ** 2 + RR.KE_RE ** 2 + 2 * r * RR.KE_RE * np.sin(el)) - RR.KE_RE + ralt
    s = RR.KE_RE * np.arcsin(r * np.cos(el) / (RR.KE_RE + h - ralt))
    x = s * np.sin(az) + (rlon - R.CENTER_LON) * RR.KM_PER_DEG * np.cos(np.radians(R.CENTER_LAT))
    y = s * np.cos(az) + (rlat - R.CENTER_LAT) * RR.KM_PER_DEG
    h0, h10, _, _ = RR._iso_heights(tmid, ERA['sl'])
    ok = np.isfinite(Z) & (Z >= 5) & (np.nan_to_num(RHO, nan=1.0) >= 0.7) & (h >= h10)
    ix = ((x + HALF) // GRID_KM).astype(int); iy = ((y + HALF) // GRID_KM).astype(int)
    ok &= (ix >= 0) & (ix < NG) & (iy >= 0) & (iy < NG)
    G = np.full(NG * NG, -np.inf, np.float32)
    np.maximum.at(G, (ix[ok] * NG + iy[ok]), Z[ok])
    G = G.reshape(NG, NG)                       # [ix, iy]
    empty = ~np.isfinite(G)
    G = np.where(empty, ndimage.maximum_filter(G, size=3, mode='constant', cval=-np.inf), G)
    return tmid, np.where(np.isfinite(G), G, np.nan).astype(np.float32)


def segment(G):
    F = ndimage.gaussian_filter(np.nan_to_num(G, nan=0.0), 1.0)
    mask = F >= THR
    if not mask.any():
        return np.zeros(G.shape, np.int32)
    mk = h_maxima(np.where(mask, F, 0).astype(np.float64), H_DB) & mask
    comp, nc_ = ndimage.label(mask)
    markers, nm = ndimage.label(mk)
    has = np.zeros(nc_ + 1, bool); has[np.unique(comp[markers > 0])] = True
    for c in np.flatnonzero(~has[1:]) + 1:
        pos = ndimage.maximum_position(F, comp, c)
        nm += 1; markers[pos] = nm
    lab = watershed(-F, markers, mask=mask)
    area = np.bincount(lab.ravel())
    small = area < MIN_AREA; small[0] = False
    lab[small[lab]] = 0
    _, lab = np.unique(lab, return_inverse=True)
    return lab.reshape(G.shape).astype(np.int32)


def do_hour(tf):
    out = OUTG / (tf.stem.replace('rma1_small_', '') + '.npz')
    if out.exists():
        return out
    times, labs, zs = [], [], []
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(tf) as t:
        for mem in t.getmembers():
            if not (mem.isfile() and mem.name.endswith('_SUR.nc') and '/' not in mem.name):
                continue
            t.extract(mem, tmp, filter='data')
            try:
                res = z10_grid(Path(tmp) / mem.name)
            except Exception as e:
                print('  skip', mem.name, repr(e)[:80], flush=True); res = None
            (Path(tmp) / mem.name).unlink(missing_ok=True)
            if res is None:
                continue
            tm, G = res
            times.append(tm.value); labs.append(segment(G))
            zs.append(np.clip(np.nan_to_num((G + 32) * 2, nan=0), 0, 255).astype(np.uint8))
    if times:
        o = np.argsort(times)
        np.savez_compressed(out, times=np.array(times, np.int64)[o], labels=np.stack(labs)[o], z10=np.stack(zs)[o])
    return out


def cell_rows(t, lab, z):
    n = lab.max()
    if n == 0:
        return pd.DataFrame()
    idx = np.arange(1, n + 1)
    area = ndimage.sum_labels(np.ones_like(lab), lab, idx)
    cxi, cyi = np.array(ndimage.center_of_mass(np.ones_like(lab), lab, idx)).T
    zmax = ndimage.maximum(z / 2 - 32, lab, idx)
    return pd.DataFrame({'time_ns': t, 'seg': idx, 'area_km2': area * GRID_KM ** 2,
                         'diam_km': 2 * np.sqrt(area * GRID_KM ** 2 / np.pi),
                         'cx': -HALF + (cxi + 0.5) * GRID_KM, 'cy': -HALF + (cyi + 0.5) * GRID_KM, 'zmax': zmax})


def track_all(files, motion_t, motion_v):
    rows, prev, prev_t, next_id = [], None, None, 0
    for f in files:
        z = np.load(f)
        for t, lab, zz in zip(z['times'], z['labels'], z['z10']):
            C = cell_rows(t, lab, zz)
            ids = np.zeros(lab.max() + 1, np.int64)
            merged = np.zeros(lab.max() + 1, bool); new = np.ones(lab.max() + 1, bool)
            if prev is not None and t - prev_t <= 15 * MIN and lab.max() > 0:
                i = min(np.searchsorted(motion_t, t), len(motion_t) - 1)
                dt = (t - prev_t) / MIN
                sx, sy = (int(round(v * dt / GRID_KM)) for v in motion_v[i])
                P = ndimage.shift(prev[0], (sx, sy), order=0, mode='constant', cval=0)
                both = (P > 0) & (lab > 0)
                pair = pd.Series(1, index=pd.MultiIndex.from_arrays([lab[both], P[both]])).groupby(level=[0, 1]).sum()
                used, claimed = set(), set()
                for (c, p), cnt in pair.sort_values(ascending=False).items():
                    if c not in claimed and p not in used:
                        ids[c] = prev[1][p]; new[c] = False; claimed.add(c); used.add(p)
                for c, g in pair.groupby(level=0):
                    if len(g) > 1:
                        v = np.sort(g.to_numpy())
                        merged[c] = v[-2] >= 0.2 * v.sum()
            for c in range(1, lab.max() + 1):
                if new[c]:
                    ids[c] = next_id; next_id += 1
            if len(C):
                C['cell'] = ids[C.seg]; C['merged'] = merged[C.seg]; C['new'] = new[C.seg]
                rows.append(C)
            prev, prev_t = (lab, ids), t
    return pd.concat(rows, ignore_index=True)


def main():
    OUTG.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    ERA['sl'] = RR.load_era5_freezing_level()
    tars = sorted(SMALL.glob('rma1_small_*.tar'))
    t0 = time.time()
    with Pool(NPROC) as pool:
        files = pool.map(do_hour, tars, chunksize=1)
    files = sorted(f for f in files if f.exists())
    print(f'{len(files)} hours gridded, {time.time() - t0:.0f} s', flush=True)
    import grid_jumps as GJ
    g0, _ = R.load_flashes()
    minutes = pd.DatetimeIndex(R.coverage_minutes(g0)).asi8
    mv = GJ.storm_motion(minutes)
    C = track_all(files, minutes, mv)
    C['time'] = pd.to_datetime(C.time_ns, utc=True)
    C.to_parquet(OUT / 'cells.parquet')
    g = C.groupby('cell')
    tr = pd.DataFrame({'n_vol': g.size(), 'first': g.time_ns.min(), 'last': g.time_ns.max(), 'zmax': g.zmax.max()})
    tr['life_min'] = (tr['last'] - tr['first']) / MIN
    print(f'{len(C)} cell-volumes, {len(tr)} tracks; volumes {C.time_ns.nunique()}')
    print('cell diameter km q25/50/75/90:', C.diam_km.quantile([.25, .5, .75, .9]).round(1).tolist())
    multi = tr[tr.n_vol >= 2]
    print('track life (min, tracks seen in >= 2 volumes) q25/50/75:', multi.life_min.quantile([.25, .5, .75]).round(0).tolist(),
          f'share 20-60 min {multi.life_min.between(20, 60).mean():.2f}; single-volume tracks {(tr.n_vol == 1).mean():.2f}')
    print('merged share of cell-volumes:', round(C.merged.mean(), 3))


if __name__ == '__main__':
    main()

"""RMA1 (Cordoba C-band dual-pol radar) volume scans -> 5-km grids of lightning-relevant quantities -> storm objects.

Input: hourly tar files from NCAR EOL dataset 553.022, either full (rma1/<YYYYMMDD>/rma1_cfrad_<YYYYMMDD>_<HH>.tar)
or reduced by models/rma1_reduce.py (rma1/small/rma1_small_<YYYYMMDD>_<HH>.tar, ~3 MB instead of ~660 MB).
Only the full volume scans (15 elevations, 0.6-30 deg, ~6.5 min, 450 m gates) are used; the short 3-sweep scans are skipped.

Per volume, on the same 40x40 grid of 5-km cells as the ABI cache (100 km around the LMA centre):
  ice_mass_kg      precipitation-ice mass between the 0 C and -40 C levels, from reflectivity
                   (M = 1000*pi*rho_i*N0^(3/7)*(5.28e-18*Z/720)^(4/7) g m-3, Carey & Rutledge 2000)
  vol35_m10_km3    volume with Z >= 35 dBZ above the -10 C level (graupel / hail proxy)
  vol30_m10_km3    volume with Z >= 30 dBZ above the -10 C level
  top30_km, top40_km   highest gate with Z >= 30 / 40 dBZ (km above sea level)
  zdrcol_km3       ZDR >= 1 dB with Z >= 20 dBZ and rhoHV >= 0.9, 0.5 km or more above the 0 C level (updraft column)
  kdpcol_km3       KDP >= 0.75 deg/km above the 0 C level
Temperature levels: 0 C from ERA5 zero_degree_level at the radar; -10/-20/-40 C from ERA5 pressure levels when
available, otherwise 0 C height + 1.54 / 3.08 / 6.15 km (6.5 K/km).
Gate geometry: 4/3 effective earth radius; gate volume = range step x (r * 1 deg)^2 (1 deg beam, 1 deg rays).
"""
import tarfile
import time
import tempfile
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

import relampago_lib as R

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'rma1'
CACHE_DIR = ROOT / 'results_radar' / 'volumes'
KM_PER_DEG = 6371.0 * np.pi / 180
KE_RE = 4.0 / 3.0 * 6371.0
BEAM = np.radians(1.0)
FIELDS = ['ice_mass_kg', 'vol35_m10_km3', 'vol30_m10_km3', 'top30_km', 'top40_km', 'zdrcol_km3', 'kdpcol_km3', 'n_gates']
MAXFIELDS = {'top30_km', 'top40_km'}


def _iso_heights(t, era5_sl):
    """0, -10, -20, -40 C heights (km above sea level) near the radar at time t (UTC Timestamp)."""
    h0 = float(era5_sl.sel(valid_time=t.tz_localize(None), method='nearest')) / 1000 + 0.48
    return h0, h0 + 1.54, h0 + 3.08, h0 + 6.15


def load_era5_freezing_level(lat=-31.44, lon=-64.19):
    import xarray as xr
    ds = xr.open_mfdataset(sorted(str(p) for p in (ROOT / 'era5').glob('sl_*.nc')), combine='by_coords')
    return ds['deg0l'].sel(latitude=lat, longitude=lon, method='nearest').load()


def volume_grids(path, era5_sl):
    d = nc.Dataset(path)
    nsw = len(d.dimensions['sweep'])
    if nsw < 10:
        d.close()
        return None
    t_end = pd.Timestamp(nc.num2date(d['time'][-1], d['time'].units, only_use_cftime_datetimes=False)).tz_localize('UTC')
    rlat, rlon, ralt = float(d['latitude'][...]), float(d['longitude'][...]), float(d['altitude'][...]) / 1000
    rng = d['range'][:].astype(float) / 1000
    el = np.radians(d['elevation'][:].astype(float))[:, None]
    az = np.radians(d['azimuth'][:].astype(float))[:, None]
    shape = (len(d.dimensions['time']), len(d.dimensions['range']))
    get = lambda *names: next((np.ma.filled(d[v][:].astype('float32'), np.nan) for v in names if v in d.variables),
                              np.full(shape, np.nan, 'float32'))
    if not any(v in d.variables for v in ('DBZH', 'TH')):
        d.close()
        return None
    Z, ZDR, KDP, RHO = get('DBZH', 'TH'), get('ZDR', 'TDR'), get('KDP'), get('RHOHV')
    d.close()
    r = rng[None, :]
    h = np.sqrt(r ** 2 + KE_RE ** 2 + 2 * r * KE_RE * np.sin(el)) - KE_RE + ralt
    s = KE_RE * np.arcsin(r * np.cos(el) / (KE_RE + h - ralt))
    ex, ny = s * np.sin(az), s * np.cos(az)
    x = ex + (rlon - R.CENTER_LON) * KM_PER_DEG * np.cos(np.radians(R.CENTER_LAT))
    y = ny + (rlat - R.CENTER_LAT) * KM_PER_DEG
    dr = rng[1] - rng[0]
    vol = dr * (r * BEAM) ** 2 * np.ones_like(h)
    h0, h10, h20, h40 = _iso_heights(t_end, era5_sl)
    met = np.isfinite(Z) & (Z >= 5) & (np.nan_to_num(RHO, nan=1.0) >= 0.7)
    inside = (np.abs(x) < R.RADIUS_KM) & (np.abs(y) < R.RADIUS_KM)
    ok = met & inside
    iy = ((y + R.RADIUS_KM) // R.BASE_CELL_KM).astype(int)
    ix = ((x + R.RADIUS_KM) // R.BASE_CELL_KM).astype(int)
    cell = np.where(ok, iy * R.NB + ix, -1)
    m = R.NB * R.NB
    Zl = 10 ** (Z / 10)
    mass = 1000 * np.pi * 917 * (4e6) ** (3 / 7) * (5.28e-18 * Zl / 720) ** (4 / 7)        # g m-3
    mixed = (h >= h0) & (h <= h40)
    out = {}

    def acc(mask, w):
        c = cell[mask & (cell >= 0)]
        return np.bincount(c, weights=w[mask & (cell >= 0)], minlength=m)

    out['ice_mass_kg'] = acc(ok & mixed, mass * vol * 1e9 / 1000)                         # g m-3 * km3 -> kg
    out['vol35_m10_km3'] = acc(ok & (h >= h10) & (Z >= 35), vol)
    out['vol30_m10_km3'] = acc(ok & (h >= h10) & (Z >= 30), vol)
    out['zdrcol_km3'] = acc(ok & (h >= h0 + 0.5) & (Z >= 20) & (np.nan_to_num(RHO) >= 0.9) & (ZDR >= 1), vol)
    out['kdpcol_km3'] = acc(ok & (h >= h0) & (KDP >= 0.75), vol)
    out['n_gates'] = acc(ok, np.ones_like(h))
    for name, thr in [('top30_km', 30), ('top40_km', 40)]:
        sel = ok & (Z >= thr)
        top = np.full(m, np.nan)
        if sel.any():
            np.fmax.at(top, cell[sel], h[sel])
        out[name] = top
    return t_end, {k: v.reshape(R.NB, R.NB).astype('float32') for k, v in out.items()}, (h0, h10, h20, h40)


def process_all(verbose=True):
    """Process every hourly file not yet cached; one npz per hour in results_radar/volumes/.
    All hours go through the reduced format (models/rma1_reduce.py: 4 fields, 8-bit, gates >= 5 dBZ), so full tars
    in rma1/<day>/ are first shrunk on the cluster into rma1/small/; files uploaded already reduced go straight into
    rma1/small/. Echo tops/volumes are identical to the full files; ice mass is ~3% lower (rounding down)."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / 'models'))
    import rma1_reduce as RD
    SMALL = RAW / 'small'
    SMALL.mkdir(parents=True, exist_ok=True)
    for tf in sorted(RAW.glob('*/rma1_cfrad_*.tar')):
        if time.time() - tf.stat().st_mtime < 180:          # still being uploaded
            continue
        try:
            RD.reduce_tar(tf, SMALL)
        except (tarfile.ReadError, EOFError, OSError) as e:
            print(f'{tf.name}: unreadable ({e}), skipped', flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    era5_sl = load_era5_freezing_level()
    for tf in sorted(SMALL.glob('rma1_small_*.tar')):
        out = CACHE_DIR / (tf.stem + '.npz')
        if out.exists() or time.time() - tf.stat().st_mtime < 180:      # cached, or still being uploaded
            continue
        times, grids, iso = [], {k: [] for k in FIELDS}, []
        try:
            members = tarfile.open(tf).getmembers()
        except tarfile.ReadError as e:
            print(f'{tf.name}: unreadable ({e}), skipped', flush=True)
            continue
        with tempfile.TemporaryDirectory(dir=CACHE_DIR) as tmp, tarfile.open(tf) as t:
            for mem in members:
                if not (mem.isfile() and mem.name.endswith('_SUR.nc') and '/' not in mem.name):
                    continue
                t.extract(mem, tmp, filter='data')
                try:
                    res = volume_grids(Path(tmp) / mem.name, era5_sl)
                except Exception as e:
                    print('  skip', mem.name, repr(e)[:80], flush=True)
                    res = None
                finally:
                    (Path(tmp) / mem.name).unlink(missing_ok=True)
                if res is None:
                    continue
                te, g, hs = res
                times.append(te.value); iso.append(hs)
                for k in FIELDS:
                    grids[k].append(g[k])
        if times:
            np.savez_compressed(out, times=np.array(times, np.int64), iso=np.array(iso), **{k: np.stack(v) for k, v in grids.items()})
        if verbose:
            print(f'{tf.name}: {len(times)} volumes', flush=True)


def load_cache():
    files = sorted(CACHE_DIR.glob('*.npz'))
    if not files:
        return None
    parts = [dict(np.load(f)) for f in files]
    z = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(z['times'])
    return {k: v[o] for k, v in z.items()}


def object_radar_features(O, max_age_min=12):
    """Radar quantities summed (maxima for echo tops) over each object's footprint (same footprint as ABI),
    from the latest volume that ended at most max_age_min before the end of the minute; plus change vs the
    previous volume. Object-minutes without a recent volume get NaN."""
    z = load_cache()
    cols = FIELDS[:-1] + ['d_' + f for f in ('ice_mass_kg', 'vol35_m10_km3', 'zdrcol_km3', 'top30_km')]
    out = pd.DataFrame(np.nan, index=O.index, columns=cols)
    if z is None:
        return out
    st = z['times']
    centers = -R.RADIUS_KM + (np.arange(R.NB) + 0.5) * R.BASE_CELL_KM
    CY, CX = np.meshgrid(centers, centers, indexing='ij')
    MIN = 60_000_000_000
    end = O.time_ns.to_numpy() + MIN
    pos = np.searchsorted(st, end, side='right') - 1
    age = (end - st[np.clip(pos, 0, None)]) / MIN
    ok = (pos >= 0) & (age <= max_age_min)
    rad = np.clip(O.spread_km.to_numpy() * 1.5, 10, 40)
    cx, cy = O.cx.to_numpy(), O.cy.to_numpy()
    vals = np.full((len(O), len(cols)), np.nan)

    def agg(p, fp):
        return [np.nanmax(z[f][p][fp]) if f in MAXFIELDS and np.isfinite(z[f][p][fp]).any() else
                (np.nan if f in MAXFIELDS else float(z[f][p][fp].sum())) for f in FIELDS[:-1]]

    for i in np.flatnonzero(ok):
        fp = (CX - cx[i]) ** 2 + (CY - cy[i]) ** 2 <= rad[i] ** 2
        if not fp.any():
            continue
        p = pos[i]
        a = agg(p, fp)
        vals[i, :len(a)] = a
        if p > 0 and 4 <= (st[p] - st[p - 1]) / MIN <= 12:
            b = dict(zip(FIELDS[:-1], agg(p - 1, fp)))
            cur = dict(zip(FIELDS[:-1], a))
            vals[i, len(a):] = [np.log1p(cur['ice_mass_kg']) - np.log1p(b['ice_mass_kg']),
                                np.log1p(cur['vol35_m10_km3']) - np.log1p(b['vol35_m10_km3']),
                                np.log1p(cur['zdrcol_km3']) - np.log1p(b['zdrcol_km3']),
                                np.nan_to_num(cur['top30_km']) - np.nan_to_num(b['top30_km'])]
    out[:] = vals
    # temperature levels of the matched volume (0 C, -10 C, -40 C heights, km) and its age at the end of the minute
    iso = np.full((len(O), 4), np.nan); iso[ok] = z['iso'][pos[ok]]
    out['h0_km'], out['h10_km'], out['h40_km'] = iso[:, 0], iso[:, 1], iso[:, 3]
    out['vol_age_min'] = np.where(ok, age, np.nan)
    return out

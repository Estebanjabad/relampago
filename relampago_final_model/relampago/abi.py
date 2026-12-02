"""ABI: GOES-East (GOES-16, then GOES-19) full-disk scans from NOAA's AWS archive -> per-scan 5-km cell summaries.

For each full-disk scan whose mid-scan time falls in a processed day (or up to MAX_ABI_AGE_MIN before it):
  1. 10.3 um (C13) brightness temperature: from L1b radiances (Planck; DQF != 0 -> NaN) before ABI_CMIP_FROM, from the
     L2 CMIP product (CMI - 273.15) after it, as in the thesis' ABI file. Bands C07, C08, C11, C14, C15 from L1b.
  2. Nearest-neighbour resampling (pyresample, radius 5 km) to the thesis' 400 x 400 lon/lat grid around Cordoba.
  3. Parallax: pixel positions moved for an assumed cloud height (16 km if Tb < -60 C, 12 km if -60..-40 C, else 0).
  4. Summaries per 5-km cell inside RADIUS_KM (40 x 40 cells): min / sum / count of C13 Tb and counts colder than
     -40/-50/-60 C; and from the extra bands: water-vapour minus window (C08 - C13) maximum and pixel counts above 0 and
     -2 K (overshooting tops), cold-pixel sums of C07 - C13, C11 - C14, C13 - C15, minimum C08.
Only the HDF5 chunks of the window around Cordoba are read (HTTP range requests), so a scan costs a few MB.
One .npz per scan in RAW_ABI (the pixels are not kept); load_caches() stacks them.
"""
import os
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import config as C

NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'
# the thesis' 400 x 400 lon/lat grid: (-65.16, -32.6, -63.04, -30.8) around Cordoba, i.e. centre +-1.06 deg lon, +-0.9 deg lat
EXTENT = (round(C.CENTER_LON - 1.06, 4), round(C.CENTER_LAT - 0.9, 4), round(C.CENTER_LON + 1.06, 4), round(C.CENTER_LAT + 0.9, 4))
N = 400
LONS_MAPA, LATS_MAPA = np.meshgrid(np.linspace(EXTENT[0], EXTENT[2], N), np.linspace(EXTENT[3], EXTENT[1], N))
COLD_C = (-40, -50, -60)
C13_FIELDS = {'min_tb': np.float32, 'sum_tb': np.float32, 'n_valid': np.int16, 'n_le_40': np.int16, 'n_le_50': np.int16,
              'n_le_60': np.int16}
EXTRA_FIELDS = ['n_px', 'max_wvir', 'n_wvir0', 'n_wvirm2', 'n_cold', 'sum_d0713', 'sum_d1114', 'sum_d1315', 'min_c08']
_AREA_CACHE, _FS, _TARGET = {}, None, None


# ------------------------------------------------------------------ listing
def _list(prefix, bucket):
    keys, token = [], None
    while True:
        url = f'{bucket}/?list-type=2&prefix={prefix}' + (f'&continuation-token={urllib.request.quote(token)}' if token else '')
        for k in range(6):
            try:
                x = ET.fromstring(urllib.request.urlopen(url, timeout=60).read()); break
            except Exception:
                if k == 5:
                    raise
                time.sleep(3)
        keys += [c.find(NS + 'Key').text for c in x.iter(NS + 'Contents')]
        nt = x.find(NS + 'NextContinuationToken')
        if nt is None:
            return keys
        token = nt.text


def _hour_scans(h):
    """Keys of one hour's full-disk scans: {scan start: {band: key}} for the C13 source of that date and the extra bands."""
    cmip = h >= pd.Timestamp(C.ABI_CMIP_FROM, tz='UTC')
    out = {}
    for prod in ('ABI-L1b-RadF',) + (('ABI-L2-CMIPF',) if cmip else ()):
        for k in _list(f'{prod}/{h:%Y}/{h:%j}/{h:%H}/', C.aws(h)):
            m = re.search(r'M\d(C\d\d)_G1\d_s(\d{14})_', k)
            if not m:
                continue
            band, s = m.group(1), m.group(2)
            if prod == 'ABI-L1b-RadF' and band in C.ABI_EXTRA + ([] if cmip else ['C13']):
                out.setdefault(s, {})[band] = k
            elif prod == 'ABI-L2-CMIPF' and band == 'C13':
                out.setdefault(s, {})['C13'] = k
    return out


def scan_list(days):
    hrs = set()
    for d in days:
        d0 = pd.Timestamp(d, tz='UTC')
        hrs |= set(pd.date_range(d0 - pd.Timedelta(hours=1), d0 + pd.Timedelta(hours=23), freq='h'))
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(_hour_scans, sorted(hrs)))
    rows = [{'start': s, **v} for r in res for s, v in r.items() if 'C13' in v]
    return pd.DataFrame(rows).sort_values('start').reset_index(drop=True)


# ------------------------------------------------------------------ reading one band of one scan
def _target():
    global _TARGET
    if _TARGET is None:
        from pyresample.geometry import AreaDefinition
        _TARGET = AreaDefinition('cordoba_bbox', 'Grilla Lat/Lon Cordoba', 'latlon', {'proj': 'longlat', 'datum': 'WGS84'},
                                 width=N, height=N, area_extent=EXTENT)
    return _TARGET


def _scaled(v, sl=()):
    """As netCDF4 decodes: raw * scale_factor + add_offset in the attribute dtype, _FillValue -> NaN, then float64."""
    raw = v[sl]
    if str(np.asarray(v.attrs.get('_Unsigned', b'false')).item()).strip("b'").lower() == 'true':
        raw = raw.view(raw.dtype.str.replace('i', 'u'))
    sf = np.asarray(v.attrs.get('scale_factor', np.float32(1))).ravel()[0]
    ao = np.asarray(v.attrs.get('add_offset', np.float32(0))).ravel()[0]
    a = (raw * sf + ao).astype('float64'); fv = v.attrs.get('_FillValue')
    if fv is not None:
        a[raw == np.asarray(fv).ravel()[0].astype(raw.dtype)] = np.nan
    return a


def read_band(key):
    """(scan mid-time, brightness temperature in C on the 400 x 400 grid) from a remote L1b or CMIP file."""
    import fsspec
    import h5py
    from pyresample.geometry import AreaDefinition
    from pyresample.kd_tree import resample_nearest
    global _FS
    if _FS is None:
        _FS = fsspec.filesystem('http')
    for k in range(5):
        try:
            with _FS.open(f'{C.aws(pd.to_datetime(key.split("_s")[-1][:13], format="%Y%j%H%M%S"))}/{key}', 'rb', block_size=2 ** 16, cache_type='blockcache') as f, h5py.File(f, 'r') as h:
                pa = h['goes_imager_projection'].attrs
                g = lambda n: float(np.asarray(pa[n]).item())
                hh = g('perspective_point_height')
                x = _scaled(h['x']) * hh; y = _scaled(h['y']) * hh
                gk = (len(x), len(y), float(x[0]), float(y[0]), g('longitude_of_projection_origin'))
                if gk not in _AREA_CACHE:
                    sweep = pa['sweep_angle_axis']; sweep = sweep.decode() if isinstance(sweep, bytes) else str(sweep)
                    proj = {'proj': 'geos', 'h': hh, 'lon_0': g('longitude_of_projection_origin'), 'sweep': sweep,
                            'a': g('semi_major_axis'), 'b': g('semi_minor_axis')}
                    full = AreaDefinition('goes_native', 'GOES Native Grid', 'geos', proj, width=len(x), height=len(y),
                                          area_extent=(x[0], y[-1], x[-1], y[0]))
                    el = np.r_[LONS_MAPA[0], LONS_MAPA[-1], LONS_MAPA[:, 0], LONS_MAPA[:, -1]]
                    ea = np.r_[LATS_MAPA[0], LATS_MAPA[-1], LATS_MAPA[:, 0], LATS_MAPA[:, -1]]
                    cols, rows = full.get_array_indices_from_lonlat(el, ea)
                    r0, r1 = max(0, rows.min() - 60), min(len(y), rows.max() + 61)
                    c0, c1 = max(0, cols.min() - 60), min(len(x), cols.max() + 61)
                    _AREA_CACHE[gk] = (full[r0:r1, c0:c1], r0, r1, c0, c1)
                sub, r0, r1, c0, c1 = _AREA_CACHE[gk]
                sl = (slice(r0, r1), slice(c0, c1))
                when = pd.Timestamp('2000-01-01T12:00:00', tz='UTC') + pd.Timedelta(seconds=float(h['t'][()]))
                if 'CMI' in h:
                    tb = _scaled(h['CMI'], sl).astype('float32') - np.float32(273.15)
                else:
                    rad = _scaled(h['Rad'], sl).astype('float32')
                    dqf = h['DQF'][sl]
                    fk1, fk2, bc1, bc2 = (np.float32(h[v][()]) for v in ('planck_fk1', 'planck_fk2', 'planck_bc1', 'planck_bc2'))
                    rad = np.where(dqf == 0, rad, np.float32(np.nan)); rad = np.where(rad <= 0, np.float32(np.nan), rad)
                    with np.errstate(invalid='ignore', divide='ignore'):
                        tb = (fk2 / np.log((fk1 / rad) + np.float32(1)) - bc1) / bc2 - np.float32(273.15)
            break
        except Exception:
            if k == 4:
                raise
            time.sleep(3 + 5 * k)
    return when, resample_nearest(sub, tb, _target(), radius_of_influence=5000).astype('float32')


# ------------------------------------------------------------------ binning
def parallax(tb):
    h = np.zeros_like(tb)
    h[tb < -60] = 16.0
    h[(tb >= -60) & (tb < -40)] = 12.0
    lat_r, lon_r, lon_s = np.radians(LATS_MAPA), np.radians(LONS_MAPA), np.radians(-75.2)
    lat = np.degrees(lat_r - (h / 6371.0) * np.tan(lat_r))
    lon = np.degrees(lon_r - (h / 6371.0) * np.sin(lon_r - lon_s))
    return lat, lon


def _cells(lat, lon, valid):
    x, y = C.xy_km(lat, lon)
    iy = np.clip(((y[valid] + C.RADIUS_KM) // C.BASE_CELL_KM).astype(int), 0, C.NB - 1)
    ix = np.clip(((x[valid] + C.RADIUS_KM) // C.BASE_CELL_KM).astype(int), 0, C.NB - 1)
    return iy * C.NB + ix


def bin_c13(tb, lat, lon):
    valid = np.isfinite(lat) & np.isfinite(lon) & (C.haversine_km(lat, lon) <= C.RADIUS_KM) & np.isfinite(tb)
    cell, t, m = _cells(lat, lon, valid), tb[valid].astype(np.float64), C.NB * C.NB
    out = {'n_valid': np.bincount(cell, minlength=m), 'sum_tb': np.bincount(cell, weights=t, minlength=m)}
    mn = np.full(m, np.inf); np.minimum.at(mn, cell, t); mn[out['n_valid'] == 0] = np.nan
    out['min_tb'] = mn
    for c in COLD_C:
        out[f'n_le_{abs(c)}'] = np.bincount(cell[t <= c], minlength=m)
    return {k: v.reshape(C.NB, C.NB).astype(C13_FIELDS[k]) for k, v in out.items()}


def bin_extra(tb, lat, lon, ch):
    v = np.isfinite(lat) & np.isfinite(lon) & (C.haversine_km(lat, lon) <= C.RADIUS_KM) & np.isfinite(tb)
    for c in ch.values():
        v &= np.isfinite(c)
    cell, m = _cells(lat, lon, v), C.NB * C.NB
    t = tb[v].astype(float); c07, c08, c11, c14, c15 = (ch[k][v].astype(float) for k in C.ABI_EXTRA)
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
    return {k: v.reshape(C.NB, C.NB).astype(np.float32) for k, v in out.items()}


def process_scan(row):
    dest = C.RAW_ABI / f'{row["start"]}.npz'
    if dest.exists():
        return 'done', 0
    when, tb = read_band(row['C13'])
    lat, lon = parallax(tb)
    res = {'time_ns': np.int64(when.value), 'source': 'CMIP' if 'CMIP' in row['C13'] else 'L1b'}
    res.update({f'c13_{k}': v for k, v in bin_c13(tb, lat, lon).items()})
    ch, n_bad = {}, 0
    for b in C.ABI_EXTRA:
        key = row.get(b)
        try:
            if not isinstance(key, str):
                raise FileNotFoundError(b)
            ch[b] = read_band(key)[1].astype(np.float16).astype(np.float32)   # float16, as the thesis' extra-band files
        except Exception:
            ch[b] = np.full((N, N), np.nan, np.float32); n_bad += 1
    res['have_extra'] = not all(np.isnan(v).all() for v in ch.values())
    res.update({f'x_{k}': v for k, v in bin_extra(tb, lat, lon, ch).items()})
    tmp = str(dest) + '.partial.npz'
    np.savez_compressed(tmp, **res)
    os.replace(tmp, dest)
    return 'ok', n_bad


def download(days, workers=16):
    C.RAW_ABI.mkdir(parents=True, exist_ok=True)
    S = scan_list(days)
    todo = [r.to_dict() for _, r in S.iterrows() if not (C.RAW_ABI / f'{r.start}.npz').exists()]
    print(f'ABI: {len(S)} scans listed, {len(todo)} to process', flush=True)
    t0, bad, err = time.time(), 0, 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(process_scan, r): r['start'] for r in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                bad += f.result()[1]
            except Exception as e:
                err += 1; print(f'  ABI scan {futs[f]} FAILED: {e!r}'[:200], flush=True)
            if i % 100 == 0 or i == len(todo):
                el = (time.time() - t0) / 60
                print(f'  ABI {i}/{len(todo)} | missing extra-band files {bad} | failed scans {err} | {el:.0f} min, '
                      f'~{el / i * (len(todo) - i):.0f} min left', flush=True)


def load_caches():
    """Stack the per-scan summaries: (C13 cache dict, extra cache dict), both with 'times' sorted, like the thesis' caches."""
    files = sorted(p for p in C.RAW_ABI.glob('*.npz') if not p.name.endswith('.partial.npz'))
    zs = [np.load(p) for p in files]
    t = np.array([int(z['time_ns']) for z in zs], np.int64)
    o = np.argsort(t, kind='stable'); t = t[o]; zs = [zs[i] for i in o]
    keep = np.r_[True, np.diff(t) != 0]                      # one entry per scan time
    zs = [z for z, k in zip(zs, keep) if k]; t = t[keep]
    c13 = {'times': t, **{k: np.stack([z[f'c13_{k}'] for z in zs]) for k in C13_FIELDS}}
    ex = {'times': t, 'have': np.array([bool(z['have_extra']) for z in zs]),
          **{k: np.stack([z[f'x_{k}'] for z in zs]) for k in EXTRA_FIELDS}}
    for k in ('max_wvir', 'min_c08'):                         # scans without extra bands: NaN / 0, as in the thesis cache
        ex[k][~ex['have']] = np.nan
    for k in set(EXTRA_FIELDS) - {'max_wvir', 'min_c08'}:
        ex[k][~ex['have']] = 0
    return c13, ex

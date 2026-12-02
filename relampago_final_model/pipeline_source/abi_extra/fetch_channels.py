"""Strategy 4: extra ABI channels for every scan in abi_tb_relampago_filled.nc.

For each scan, the L1b RadF files of channels C07, C08, C11, C14 and C15 with the same scan start as the C13 file are
downloaded, converted to brightness temperature (Planck, DQF != 0 -> NaN, as for C13 in abi_fill/abi_process.py),
resampled with the same nearest-neighbour step to the same 400x400 grid, saved as float16 in scans/<time_ns>.npz
and the raw files deleted. Resumable.

python -P fetch_channels.py list            # -> scan_keys.csv (scan time -> key per channel)
python -P fetch_channels.py run [workers] [limit]
"""
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'abi_fill'))
import abi_process as A  # noqa: E402

CHANNELS = ['C07', 'C08', 'C11', 'C14', 'C15']
NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'
OUT = HERE / 'scans'; TMP = HERE / 'tmp'


def scan_times():
    z = np.load(ROOT / 'results_gridded' / 'abi_cell_cache.npz')
    t = z['times'][z['n_valid'].sum(axis=(1, 2)) > 0]
    return pd.to_datetime(t, utc=True)


def list_hour(prefix):
    keys, token = [], None
    while True:
        url = f'{A.BASE}/?list-type=2&prefix={prefix}' + (f'&continuation-token={urllib.parse.quote(token)}' if token else '')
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


def build_list():
    import urllib.parse  # noqa: F401
    st = scan_times()
    hours = sorted(set((st - pd.Timedelta(minutes=12)).floor('h')) | set(st.floor('h')))
    with ThreadPoolExecutor(32) as ex:
        res = dict(zip(hours, ex.map(lambda h: list_hour(f'ABI-L1b-RadF/{h:%Y}/{h:%j}/{h:%H}/'), hours)))
    rows = []
    for h, keys in res.items():
        for k in keys:
            m = re.search(r'M\d(C\d\d)_G16_s(\d{13})(\d)_', k)
            if m and m.group(1) in CHANNELS + ['C13']:
                s = pd.to_datetime(m.group(2), format='%Y%j%H%M%S', utc=True) + pd.Timedelta(seconds=int(m.group(3)) / 10)
                rows.append((m.group(1), s, k))
    K = pd.DataFrame(rows, columns=['ch', 'start', 'key']).drop_duplicates('key')
    W = K.pivot_table(index='start', columns='ch', values='key', aggfunc='first').sort_index()
    # the stored scan time is the file's mid-scan time 't': take the latest scan start <= scan time, <= 12 min before
    starts = W.index.asi8
    pos = np.searchsorted(starts, st.asi8, side='right') - 1
    okp = (pos >= 0) & ((st.asi8 - starts[np.clip(pos, 0, None)]) <= 12 * 60e9)
    out = pd.DataFrame({'time_ns': st.asi8, 'start': W.index[np.clip(pos, 0, None)]})
    for c in CHANNELS:
        out[c] = np.where(okp, W[c].reindex(out.start).to_numpy(), None)
    out.to_csv(HERE / 'scan_keys.csv', index=False)
    print(f'{len(out)} scans; all 5 channels found for {out[CHANNELS].notna().all(axis=1).sum()}; '
          f'missing per channel {out[CHANNELS].isna().sum().to_dict()}')


_FS = None


def read_remote(key):
    """Brightness temperature on the 400x400 grid from a remote L1b file, reading only the HDF5 chunks of our window
    (64-KB block cache over HTTP range requests). Same steps as abi_process.process_file."""
    import fsspec
    import h5py
    from pyresample.geometry import AreaDefinition
    from pyresample.kd_tree import resample_nearest
    global _FS
    if _FS is None:
        _FS = fsspec.filesystem('http')
    def scaled(v, sl=()):
        # as netCDF4: raw * scale_factor + add_offset in the attribute's dtype (float32), fill -> NaN, then float64
        raw = v[sl]
        if str(np.asarray(v.attrs.get('_Unsigned', b'false')).item()).strip("b'").lower() == 'true':
            raw = raw.view(raw.dtype.str.replace('i', 'u'))
        sf = np.asarray(v.attrs.get('scale_factor', np.float32(1))).ravel()[0]
        ao = np.asarray(v.attrs.get('add_offset', np.float32(0))).ravel()[0]
        a = (raw * sf + ao).astype('float64'); fv = v.attrs.get('_FillValue')
        if fv is not None:
            a[raw == np.asarray(fv).ravel()[0].astype(raw.dtype)] = np.nan
        return a
    for k in range(5):
        try:
            with _FS.open(f'{A.BASE}/{key}', 'rb', block_size=2 ** 16, cache_type='blockcache') as f, h5py.File(f, 'r') as h:
                pa = h['goes_imager_projection'].attrs
                g = lambda n: float(np.asarray(pa[n]).item())
                hh = g('perspective_point_height')
                x = scaled(h['x']) * hh; y = scaled(h['y']) * hh
                gk = (len(x), len(y), float(x[0]), float(y[0]), g('longitude_of_projection_origin'))
                if gk not in A._AREA_CACHE:
                    sweep = pa['sweep_angle_axis']; sweep = sweep.decode() if isinstance(sweep, bytes) else str(sweep)
                    proj = {'proj': 'geos', 'h': hh, 'lon_0': g('longitude_of_projection_origin'), 'sweep': sweep,
                            'a': g('semi_major_axis'), 'b': g('semi_minor_axis')}
                    full = AreaDefinition('goes_native', 'GOES Native Grid', 'geos', proj, width=len(x), height=len(y),
                                          area_extent=(x[0], y[-1], x[-1], y[0]))
                    el = np.r_[A.LONS_MAPA[0], A.LONS_MAPA[-1], A.LONS_MAPA[:, 0], A.LONS_MAPA[:, -1]]
                    ea = np.r_[A.LATS_MAPA[0], A.LATS_MAPA[-1], A.LATS_MAPA[:, 0], A.LATS_MAPA[:, -1]]
                    cols, rows = full.get_array_indices_from_lonlat(el, ea)
                    r0, r1 = max(0, rows.min() - 60), min(len(y), rows.max() + 61)
                    c0, c1 = max(0, cols.min() - 60), min(len(x), cols.max() + 61)
                    A._AREA_CACHE[gk] = (full[r0:r1, c0:c1], r0, r1, c0, c1)
                sub, r0, r1, c0, c1 = A._AREA_CACHE[gk]
                sl = (slice(r0, r1), slice(c0, c1))
                rad = scaled(h['Rad'], sl).astype('float32')
                dqf = h['DQF'][sl]
                fk1, fk2, bc1, bc2 = (np.float32(h[v][()]) for v in ('planck_fk1', 'planck_fk2', 'planck_bc1', 'planck_bc2'))
            break
        except Exception:
            if k == 4:
                raise
            time.sleep(3 + 5 * k)
    rad = np.where(dqf == 0, rad, np.float32(np.nan)); rad = np.where(rad <= 0, np.float32(np.nan), rad)
    with np.errstate(invalid='ignore', divide='ignore'):
        tb = (fk2 / np.log((fk1 / rad) + np.float32(1)) - bc1) / bc2 - np.float32(273.15)
    return resample_nearest(sub, tb, A.TARGET, radius_of_influence=5000).astype('float32')


def process_scan(row):
    dest = OUT / f'{row["time_ns"]}.npz'
    if dest.exists():
        return row['time_ns'], 'done', 0
    arrs, n_bad = {}, 0
    for c in CHANNELS:
        key = row[c]
        if not isinstance(key, str):
            arrs[c] = np.full((A.N, A.N), np.nan, np.float16); n_bad += 1; continue
        try:
            arrs[c] = read_remote(key).astype(np.float16)
        except Exception:
            arrs[c] = np.full((A.N, A.N), np.nan, np.float16); n_bad += 1
    np.savez_compressed(str(dest) + '.partial.npz', time_ns=row['time_ns'], **arrs)
    os.replace(str(dest) + '.partial.npz', dest)
    return row['time_ns'], 'ok', n_bad


def run(workers=24, limit=None):
    OUT.mkdir(exist_ok=True); TMP.mkdir(exist_ok=True)
    S = pd.read_csv(HERE / 'scan_keys.csv')
    todo = [r for _, r in S.iterrows() if not (OUT / f'{r.time_ns}.npz').exists()]
    if limit:
        todo = todo[:int(limit)]
    t0 = time.time(); bad = 0
    with ProcessPoolExecutor(int(workers)) as ex:
        futs = [ex.submit(process_scan, r.to_dict()) for r in todo]
        for i, f in enumerate(as_completed(futs), 1):
            _, _, nb = f.result(); bad += nb
            if i % 50 == 0 or i == len(todo):
                el = (time.time() - t0) / 60
                print(f'{i}/{len(todo)} | missing channel files {bad} | {el:.0f} min, ~{el / i * (len(todo) - i):.0f} min left', flush=True)
    print('FINISHED')


if __name__ == '__main__':
    import urllib.parse  # noqa: F401
    if sys.argv[1] == 'list':
        build_list()
    else:
        run(*sys.argv[2:])

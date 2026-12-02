"""Build lma_clean-format rows from RELAMPAGO LMA level-2 archives (GHRC relampagolma v1, RELAMP_LMA_<YYYYMMDD>_level2.tar.gz)
placed in ~/lma_l2/. Each archive holds 10-min lmatools HDF5 files; the 'flashes' group has one table per file with
area, ctr_alt, ctr_lat, ctr_lon, duration, flash_id, init_alt, init_lat, init_lon, init_pts, n_points,
specific_energy, start (seconds of the UTC day), total_energy, volume.

Same selection as df_lma_definitive / RELAMPAGO_data_cleaning.ipynb: flashes with >= 5 points (the v1 release threshold)
whose centroid is within 100 km of the LMA centre; time = UTC day + start; distance_km = haversine of the centroid.

python -P models/lma_from_l2.py check 20190303     # compare with data_clean/lma_clean.parquet for a day we already have
"""
import gzip
import io
import sys
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'lma_l2'
sys.path.insert(0, str(ROOT / 'models'))
from glm_from_l2 import haversine_km  # noqa: E402

COLS = ['area', 'ctr_alt', 'ctr_lat', 'ctr_lon', 'duration', 'flash_id', 'init_alt', 'init_lat', 'init_lon', 'n_points',
        'specific_energy', 'start', 'total_energy', 'volume']


def _archive(day):
    # browsers often strip the gzip layer on download: accept .tar.gz or .tar
    hits = sorted(SRC.glob(f'RELAMP_LMA_{day}_level2.tar*'))
    if not hits:
        raise FileNotFoundError(f'no level-2 archive for {day} in {SRC}')
    return hits[0]


def describe(day):
    """Print the structure of the first HDF5 file in the archive (for checking the format)."""
    with tarfile.open(_archive(day)) as t:
        m = [x for x in t.getmembers() if x.isfile()]
        print(len(m), 'files, e.g.', [x.name for x in m[:3]])
        h = [x for x in m if x.name.endswith(('.h5', '.hdf5'))][0]
        with h5py.File(io.BytesIO(t.extractfile(h).read()), 'r') as f:
            f.visititems(lambda n, o: print(' ', n, getattr(o, 'shape', ''), getattr(o, 'dtype', '')))


def day_rows(day):
    rows = []
    d0 = pd.Timestamp(f'{day[:4]}-{day[4:6]}-{day[6:]}', tz='UTC')
    with tarfile.open(_archive(day)) as t:
        for m in t:
            if not (m.isfile() and m.name.endswith(('.h5', '.hdf5', '.h5.gz'))):
                continue
            raw = t.extractfile(m).read()
            if m.name.endswith('.gz'):          # some archives gzip each 10-min file
                raw = gzip.decompress(raw)
            with h5py.File(io.BytesIO(raw), 'r') as f:
                for name, ds in f['flashes'].items():
                    a = ds[()]
                    if len(a):
                        rows.append(pd.DataFrame({c: a[c] for c in COLS}))
    lma = pd.concat(rows, ignore_index=True)
    for c in COLS:
        lma[c] = lma[c].astype('int64' if c in ('flash_id', 'n_points') else 'float64')
    lma['distance_km'] = haversine_km(lma.ctr_lat, lma.ctr_lon)
    lma['time'] = d0 + pd.to_timedelta(lma.start, unit='s')
    lma = lma[(lma.n_points >= 5) & (lma.distance_km <= 100)]
    return lma.sort_values('time').reset_index(drop=True)


def check(day):
    new = day_rows(day)
    ref = pd.read_parquet(ROOT / 'data_clean' / 'lma_clean.parquet')
    d0 = pd.Timestamp(f'{day[:4]}-{day[4:6]}-{day[6:]}', tz='UTC')
    ref = ref[(ref.time >= d0) & (ref.time < d0 + pd.Timedelta(days=1))].reset_index(drop=True)
    print(f'{day}: lma_clean {len(ref)} | from level-2 {len(new)}')
    key = ['start', 'flash_id']
    m = ref.merge(new, on=key, how='outer', suffixes=('', '_new'), indicator=True)
    print('  matched', (m._merge == 'both').sum(), '| only clean', (m._merge == 'left_only').sum(), '| only level-2', (m._merge == 'right_only').sum())
    b = m[m._merge == 'both']
    for c in [c for c in COLS if c not in key] + ['distance_km']:
        print(f'  {c}: max |diff| {(b[c] - b[c + "_new"]).abs().max():.3g}')
    print(f'  time: max |diff| {(b.time - b.time_new).abs().max()}')


if __name__ == '__main__':
    {'describe': describe, 'check': check}[sys.argv[1]](sys.argv[2])

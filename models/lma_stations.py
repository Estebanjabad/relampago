"""LMA network state per 10-min level-2 file, from the VHF sources ('events' table) of the GHRC level-2 archives in ~/lma_l2.

Each source has 'stations' (how many stations detected it, >= 6 by the level-1 rule) and 'mask' (which stations).
The mask is stored as a 4-character hex string, so for 11 stations its lowest hex digit is cut off: only the upper
7 station bits survive (bit k of the stored value = station k+4). The station count per source is intact.

Per file: n_src, histogram of stations per source (6..11+), sources within 100 km and their station histogram, and the
share of sources each of the 7 visible stations took part in.

python -P models/lma_stations.py      -> models/cache/lma_stations.parquet  (all archives present; cached per archive)
"""
import gzip
import io
import re
import sys
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'models'))
from glm_from_l2 import haversine_km  # noqa: E402

SRC = ROOT / 'lma_l2'
OUT = ROOT / 'models' / 'cache' / 'lma_stations'
ST = list(range(6, 12))


def one_archive(path):
    day = re.search(r'RELAMP_LMA_(\d{8})_level2', path.name).group(1)
    dest = OUT / f'{day}.parquet'
    if dest.exists() and dest.stat().st_mtime > path.stat().st_mtime and 'fl100_np3' in pd.read_parquet(dest).columns:
        return dest
    rows = []
    with tarfile.open(path) as t:
        for m in t:
            if not (m.isfile() and m.name.endswith(('.h5', '.hdf5', '.h5.gz'))):
                continue
            hit = re.search(r'_(\d{8})_(\d{6})_(\d{4})\.(?:dat\.)?flash', m.name)
            start = pd.Timestamp(f'{hit.group(1)} {hit.group(2)}', tz='UTC').floor('min')
            raw = t.extractfile(m).read()
            if m.name.endswith('.gz'):
                raw = gzip.decompress(raw)
            with h5py.File(io.BytesIO(raw), 'r') as f:
                evs = [v[()] for v in f['events'].values()]
                fls = [v[()] for v in f['flashes'].values()]
            ev = np.concatenate(evs) if evs else np.zeros(0, dtype=[('stations', 'u1')])
            r = {'start': start, 'day': day, 'n_src': len(ev)}
            # flashes within 100 km (centroid) by minimum number of sources (our data uses >= 5)
            fl = np.concatenate(fls) if fls and sum(len(x) for x in fls) else None
            for k in (1, 3, 5, 10):
                r[f'fl100_np{k}'] = 0 if fl is None else int(((fl['n_points'] >= k) & (haversine_km(fl['ctr_lat'], fl['ctr_lon']) <= 100)).sum())
            if len(ev):
                s = ev['stations'].astype(int)
                d = haversine_km(ev['lat'], ev['lon']); near = d <= 100
                r['n_src_100'] = int(near.sum())
                for k in ST:
                    r[f'src_st{k}'] = int((s == k).sum() if k < 11 else (s >= 11).sum())
                    r[f'src100_st{k}'] = int((s[near] == k).sum() if k < 11 else (s[near] >= 11).sum())
                v = np.array([int(x, 16) for x in ev['mask']])
                for b in range(7):
                    r[f'vis{b}_share'] = float(((v >> b) & 1).mean())
                r['mean_st'] = float(s.mean()); r['mean_st_100'] = float(s[near].mean()) if near.any() else np.nan
            rows.append(r)
    df = pd.DataFrame(rows).sort_values('start')
    df.to_parquet(dest)
    return dest


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arcs = sorted(p for p in SRC.glob('RELAMP_LMA_*_level2.tar*') if not p.name.endswith('.part'))
    files = Parallel(n_jobs=min(16, len(arcs)))(delayed(one_archive)(p) for p in arcs)
    S = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).sort_values('start').reset_index(drop=True)
    S.to_parquet(ROOT / 'models' / 'cache' / 'lma_stations.parquet')
    print(f'{len(arcs)} archives, {len(S)} 10-min files, {S.n_src.sum():,} sources')


if __name__ == '__main__':
    main()

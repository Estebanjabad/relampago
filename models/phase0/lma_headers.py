"""Per-file LMA station status from the analysis header stored in every level-2 file (events table attribute 'header').

The header is the lma_analysis (v10.14.5R) header of the original .dat.gz file: 'Active stations: C E F ...', and per
station 'Sta_data: id name win dec_win data_ver sources % <P/P_m> active'. A station absent from the list was not used
for that file. '%' = share of the file's located sources that station took part in.

python -P models/phase0/lma_headers.py   -> models/cache/lma_headers.parquet (one row per file and listed station)
Diagnostic only; nothing in the models reads it yet.
"""
import gzip
import io
import re
import tarfile
from pathlib import Path

import h5py
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'models' / 'cache' / 'lma_headers.parquet'
STA = re.compile(r'^Sta_data:\s+(\S)\s+(\S+)\s+\d+\s+\d+\s+\d+\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)', re.M)


def one(path):
    rows = []
    with tarfile.open(path) as t:
        for m in t:
            hit = re.search(r'_(\d{8})_(\d{6})_(\d{4})\.(?:dat\.)?flash', m.name)
            if not (m.isfile() and hit):
                continue
            raw = t.extractfile(m).read()
            raw = gzip.decompress(raw) if m.name.endswith('.gz') else raw
            with h5py.File(io.BytesIO(raw), 'r') as f:
                h = list(f['events'].values())[0].attrs['header'].decode()
            start = pd.Timestamp(f'{hit.group(1)} {hit.group(2)}', tz='UTC').floor('min')
            n_ev = int(re.search(r'Number of events:\s*(\d+)', h).group(1))
            for sid, name, src, pct, ppm, act in STA.findall(h):
                rows.append({'start': start, 'station': sid, 'name': name, 'sources': int(src), 'pct': float(pct),
                             'active': act, 'n_events': n_ev})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    files = sorted((ROOT / 'lma_l2').glob('RELAMP_LMA_*_level2.tar*'))
    D = pd.concat(Parallel(n_jobs=12)(delayed(one)(p) for p in files), ignore_index=True)
    D.to_parquet(OUT, index=False)
    print(len(D), 'rows', D.start.nunique(), 'files ->', OUT)

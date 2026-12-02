"""Edge-of-domain diagnosis: LMA vs GLM flash counts per distance ring, LMA read from level 2 WITHOUT the 100-km cut.
python -P models/phase0/edge_storm.py 20190108 '16:30' '19:30'
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'models'))
import lma_from_l2 as L  # noqa: E402

def lma_all(day):
    src = L.day_rows.__code__  # reuse reader but drop the distance cut
    import tarfile, gzip, io, h5py
    rows = []; d0 = pd.Timestamp(f'{day[:4]}-{day[4:6]}-{day[6:]}', tz='UTC')
    with tarfile.open(L._archive(day)) as t:
        for m in t:
            if not (m.isfile() and m.name.endswith(('.h5', '.hdf5', '.h5.gz'))): continue
            raw = t.extractfile(m).read()
            if m.name.endswith('.gz'): raw = gzip.decompress(raw)
            with h5py.File(io.BytesIO(raw), 'r') as f:
                for _, ds in f['flashes'].items():
                    a = ds[()]
                    if len(a): rows.append(pd.DataFrame({c: a[c] for c in L.COLS}))
    x = pd.concat(rows, ignore_index=True)
    x['distance_km'] = L.haversine_km(x.ctr_lat.astype(float), x.ctr_lon.astype(float))
    x['time'] = d0 + pd.to_timedelta(x.start.astype(float), unit='s')
    return x[x.n_points >= 5]

if __name__ == '__main__':
    day, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
    D = f'{day[:4]}-{day[4:6]}-{day[6:]}'
    t0, t1 = pd.Timestamp(f'{D} {a}', tz='UTC'), pd.Timestamp(f'{D} {b}', tz='UTC')
    l = lma_all(day); l = l[(l.time >= t0) & (l.time < t1)]
    g = pd.read_parquet(ROOT / 'data_clean' / 'glm_clean.parquet'); g['time'] = pd.to_datetime(g.time, utc=True)
    g = g[(g.time >= t0) & (g.time < t1)]
    bins = [0, 60, 70, 80, 90, 95, 100, 105, 110, 115, 120, 125, 150, 200]
    out = pd.DataFrame({'GLM': pd.cut(g.distance_km, bins).value_counts().sort_index(),
                        'LMA': pd.cut(l.distance_km, bins).value_counts().sort_index()})
    out['LMA/GLM'] = (out.LMA / out.GLM).round(2)
    print(out.T.to_string())
    for r in (100, 110, 125):
        print(f'within {r} km: LMA {int((l.distance_km<=r).sum())}  GLM {int((g.distance_km<=r).sum())}  '
              f'ratio {(l.distance_km<=r).sum()/max(1,(g.distance_km<=r).sum()):.2f}')

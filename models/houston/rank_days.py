"""Rank Houston LMA (HLMA) days by GLM activity, to choose which HLMA flash files to download (EOL blocks this server).

For every UTC hour of 2022-06-01 .. 2022-09-30 (the TRACER/ESCAPE HLMA flash dataset, EOL 619.005), list the GOES-16
GLM L2 LCFA files on NOAA's AWS bucket and read every STEP-th 20-s file (STEP = 30: one per 10 min). Count flashes
within 100 km of the HLMA centre; x STEP estimates the hour's total. Output models/houston/glm_rank_hours.parquet and
glm_rank_days.csv (estimated GLM flashes per UTC day and its busiest hour). Resumable (hours already done are skipped).
Run: python -P models/houston/rank_days.py
"""
import concurrent.futures as cf
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'relampago_final_model'))
from relampago import glm as G            # noqa: E402  (list_keys, _fetch)

CENTER = (29.76, -95.37)                  # HLMA network centre (Houston)
RADIUS_KM, STEP = 100.0, 30
BUCKET = 'https://noaa-goes16.s3.amazonaws.com'
HERE = Path(__file__).resolve().parent
OUT = HERE / 'glm_rank_hours.parquet'


def hav(lat, lon):
    la, lo, la0, lo0 = map(np.radians, (lat, lon, *CENTER))
    a = np.sin((la - la0) / 2) ** 2 + np.cos(la) * np.cos(la0) * np.sin((lo - lo0) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def count_file(key):
    import h5py                            # direct read: ~300x faster than xarray, which held the GIL
    try:
        with h5py.File(io.BytesIO(G._fetch(key, BUCKET)), 'r') as f:
            if 'flash_lat' not in f or f['flash_lat'].shape[0] == 0:
                return 0
            return int((hav(f['flash_lat'][:], f['flash_lon'][:]) <= RADIUS_KM).sum())   # float32, unscaled
    except Exception:
        return -1


def one_hour(h):
    keys = G.list_keys(f'GLM-L2-LCFA/{h:%Y}/{h:%j}/{h:%H}/', BUCKET)
    sample = keys[::STEP]
    with cf.ThreadPoolExecutor(6) as ex:
        n = list(ex.map(count_file, sample))
    ok = [v for v in n if v >= 0]
    return dict(hour=h, files=len(keys), sampled=len(ok), errors=len(n) - len(ok),
                est_flashes=float(np.mean(ok) * len(keys)) if ok else np.nan)


def main():
    hours = pd.date_range('2022-06-01', '2022-09-30 23:00', freq='h', tz='UTC')
    done = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=['hour'])
    todo = [h for h in hours if h not in set(pd.to_datetime(done.hour, utc=True))]
    print(f'{len(todo)} of {len(hours)} hours to sample', flush=True)
    rows = []
    with cf.ThreadPoolExecutor(32) as ex:
        for i, r in enumerate(ex.map(one_hour, todo), 1):
            rows.append(r)
            if i % 48 == 0 or i == len(todo):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); rows = []
                done.to_parquet(OUT, index=False)
                print(f'  {i}/{len(todo)} hours', flush=True)
    H = pd.read_parquet(OUT)
    H['hour'] = pd.to_datetime(H.hour, utc=True); H['day'] = H.hour.dt.strftime('%Y-%m-%d')
    D = H.groupby('day').agg(est_glm_flashes=('est_flashes', 'sum'), busiest_hour_utc=('est_flashes', lambda s: H.loc[s.idxmax(), 'hour'].hour if s.notna().any() else -1),
                             active_hours=('est_flashes', lambda s: int((s >= 100).sum())), errors=('errors', 'sum'))
    D = D.sort_values('est_glm_flashes', ascending=False)
    D.round(0).to_csv(HERE / 'glm_rank_days.csv')
    print(D.head(30).round(0).to_string())
    print(f'days with >= 1000 est. GLM flashes: {(D.est_glm_flashes >= 1000).sum()}, total est. {D.est_glm_flashes.sum():,.0f}')


if __name__ == '__main__':
    main()

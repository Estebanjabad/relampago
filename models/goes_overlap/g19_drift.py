"""Monthly sample of GOES-19 (and GOES-16 while available) flash properties in the overlap BOX: calibration drift check."""
import sys, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ejabad/models/goes_overlap'); sys.path.insert(0, '/home/ejabad/relampago_final_model')
import download_overlap as DO
from relampago import glm as G

def sample(sat, hour):
    b = f'https://noaa-goes{sat}.s3.amazonaws.com'
    try:
        keys = G.list_keys(f'GLM-L2-LCFA/{hour:%Y}/{hour:%j}/{hour:%H}/', b)[::6]
    except Exception:
        return None
    with cf.ThreadPoolExecutor(6) as tx:
        parts = list(tx.map(lambda k: DO.one_file(k, b), keys))
    parts = [p for p in parts if p is not None]
    return pd.concat(parts).assign(sat=sat, month=hour.strftime('%Y-%m')) if parts else None

jobs = [(19, d + pd.Timedelta(hours=h)) for d in pd.date_range('2025-04-01', '2026-11-30', freq='5D') for h in (20, 22, 24)]
jobs += [(16, d + pd.Timedelta(hours=h)) for d in pd.date_range('2024-10-01', '2025-04-06', freq='5D') for h in (20, 22, 24)]
def run(j):
    return sample(*j)


if __name__ == '__main__':
  res = []
  with cf.ProcessPoolExecutor(32) as ex:
    for i, r in enumerate(ex.map(run, jobs), 1):
        if r is not None:
            res.append(r)
        if i % 50 == 0:
            print(f'{i}/{len(jobs)} hours sampled', flush=True)
  T = pd.concat(res)
  T.to_parquet('/home/ejabad/goes_overlap/drift_sample.parquet')
  s = T.groupby(['sat', 'month']).agg(n=('energy', 'size'), energy_fJ=('energy', lambda e: e.median() * 1e15),
                                      groups=('n_groups', 'median'), events=('n_events', 'median'),
                                      area_km2=('area', lambda a: a.median() / 1e6), max_event_fJ=('max_event', lambda e: e.median() * 1e15))
  print(s.round(1).to_string())

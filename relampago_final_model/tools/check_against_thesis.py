"""Compare the tables built by `pipeline.py build` (work/tables/train) with the thesis tables in data/.

python tools/check_against_thesis.py
Minutes are matched by time; storm objects by (minute, GLM flashes in the window, centroid rounded to 1 m), since object
ids depend on processing order. Reports how many rows match and, for matched objects, how many feature values are equal.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from relampago import config as C  # noqa: E402
from relampago.model import F_ABI  # noqa: E402

ref_T = pd.read_parquet(HERE / 'data' / 'minutes.parquet'); ref_O = pd.read_parquet(HERE / 'data' / 'objects.parquet')
new_T = pd.read_parquet(C.TABLES / 'train' / 'minutes.parquet'); new_O = pd.read_parquet(C.TABLES / 'train' / 'objects.parquet')

print(f'minutes: thesis {len(ref_T):,} | rebuilt {len(new_T):,}')
m = ref_T.merge(new_T, on='time', how='outer', suffixes=('', '_new'), indicator=True)
print('  ', m._merge.value_counts().to_dict())
b = m[m._merge == 'both']
for c in ['lma', 'glm', 'glm_10m', 'lma_bg', 'cv_group']:
    print(f'  {c:12s} equal in {(b[c] == b[c + "_new"]).mean():.4%} of minutes')
a = b.abi_age_min; an = b.abi_age_min_new
print(f'  abi_age_min  equal in {((a == an) | (a.isna() & an.isna())).mean():.4%} | with ABI: thesis {a.notna().sum():,}, '
      f'rebuilt {an.notna().sum():,}')

print(f'objects: thesis {len(ref_O):,} | rebuilt {len(new_O):,}')
# objects carry no centroid column in data/; match on minute + GLM counts + geometry features instead
K = ['time_ns', 'glm_1m', 'glm_2m', 'log_glm_10m_all', 'spread_km', 'min_dist']
for O in (ref_O, new_O):
    O['spread_km'] = O.spread_km.round(6); O['min_dist'] = O.min_dist.round(6); O['log_glm_10m_all'] = O.log_glm_10m_all.round(9)
mo = ref_O.merge(new_O, on=K, how='outer', suffixes=('', '_new'), indicator=True)
print('  ', mo._merge.value_counts().to_dict())
bo = mo[mo._merge == 'both']
print(f'  target lma equal in {(bo.lma == bo.lma_new).mean():.4%} of matched objects')
rows = []
for f in F_ABI:
    if f in K:
        continue
    x, y = bo[f].to_numpy(float), bo[f + '_new'].to_numpy(float)
    eq = np.isclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True)
    rows.append((f, eq.mean()))
R = pd.DataFrame(rows, columns=['feature', 'equal'])
print(f'  features equal (rel 1e-6) in matched objects: median {R.equal.median():.4%}, lowest:')
print(R.sort_values('equal').head(8).to_string(index=False))
# per-minute sums, robust to object matching
for O in (ref_O, new_O):
    O['n'] = 1
s1 = ref_O.groupby('time_ns')[['lma', 'n']].sum(); s2 = new_O.groupby('time_ns')[['lma', 'n']].sum()
j = s1.join(s2, rsuffix='_new', how='inner')
print(f'  per minute: object LMA equal in {(j.lma == j.lma_new).mean():.4%}, object count equal in {(j.n == j.n_new).mean():.4%}')

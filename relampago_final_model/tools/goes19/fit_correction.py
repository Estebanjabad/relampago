"""Fit the GOES-19 -> GOES-16 GLM correction from the April 2025 overlap (pairs.parquet + flashes/ from compare.py).

python -P models/goes_overlap/fit_correction.py [out.npz] [--exclude 2025-04-04,2025-04-05]
default out: ~/relampago_final_model/config/goes19_to_goes16.npz. --exclude leaves UTC days out (for testing).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path('/home/ejabad/goes_overlap')
args = [a for a in sys.argv[1:] if not a.startswith('--')]
out = Path(args[0]) if args else Path('/home/ejabad/relampago_final_model/config/goes19_to_goes16.npz')
excl = sys.argv[sys.argv.index('--exclude') + 1].split(',') if '--exclude' in sys.argv else []
args = [a for a in args if a not in excl]
out = Path(args[0]) if args else out


def day_ok(t):
    return ~pd.to_datetime(t).dt.strftime('%Y-%m-%d').isin(excl).to_numpy()


P = pd.read_parquet(D / 'pairs.parquet'); P = P[day_ok(P.time_16)]
fl = {}
for s in (16, 19):
    t = pd.concat([pd.read_parquet(p) for p in glob.glob(str(D / 'flashes' / f'g{s}_*.parquet')) if pd.read_parquet(p).shape[0]])
    fl[s] = t[day_ok(t.time)]
P = P.rename(columns={'max_event_16': 'max_event_16', 'max_event_19': 'max_event_19'})
qs = np.linspace(0.005, 0.995, 199)
res = {'qs': qs}
for prop in ['energy', 'area_km2', 'n_groups', 'n_events', 'n_pix', 'toe', 'max_event']:
    res[f'q19_{prop}'] = np.quantile(np.log(P[prop + '_19']), qs)
    res[f'q16_{prop}'] = np.quantile(np.log(P[prop + '_16']), qs)
e16 = np.log(fl[16].energy.to_numpy())
e19m = np.interp(np.log(fl[19].energy.to_numpy()), res['q19_energy'], res['q16_energy'])
edges = np.quantile(e16, np.linspace(0, 1, 41)); edges[0] -= 5; edges[-1] += 5
h16 = np.histogram(e16, edges)[0]; h19 = np.histogram(e19m, edges)[0]
res['energy_edges'] = edges; res['keep_prob'] = np.clip(h16 / np.maximum(h19, 1), 0, 1)
res['info'] = np.array(f'fitted on {len(P):,} same-flash pairs, 2025-04-01..06, excluding {excl or "none"}')
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, **res)
print(f'-> {out} | {res["info"]} | GOES-16 {len(fl[16]):,} / GOES-19 {len(fl[19]):,} flashes')

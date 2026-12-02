"""Add to the 5-km ABI cell cache (results_gridded/abi_cell_cache.npz) every scan of abi_tb_relampago_filled.nc
that the cache does not have yet (November 2018 and the first days of December were never binned).

Uses the binning of abi_fill/merge_abi.py, which was verified to reproduce the existing cache exactly; this script
re-checks that on a few cached scans before writing. The previous cache is kept as abi_cell_cache_before_november.npz.

python -P models/extend_abi_cache.py
"""
import shutil
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'abi_fill'))
import merge_abi as M  # noqa: E402

SRC = ROOT / 'abi_tb_relampago_filled.nc'
CACHE = ROOT / 'results_gridded' / 'abi_cell_cache.npz'
BACKUP = CACHE.with_name('abi_cell_cache_before_november.npz')


def main():
    src = nc.Dataset(SRC); src.set_auto_mask(False)
    ns = (pd.Timestamp('2000-01-01T11:43:21') + pd.to_timedelta(src['time'][:].astype('int64'), unit='ns'))
    tns = pd.DatetimeIndex(ns).tz_localize('UTC').asi8
    z = dict(np.load(CACHE, allow_pickle=False))
    have = set(z['times'].tolist())
    # same scan dropped by the cleaning (fill value at the time origin)
    todo = [i for i, t in enumerate(tns) if t not in have and pd.Timestamp(t, tz='UTC') > pd.Timestamp('2018-01-01', tz='UTC')]
    print(f'{len(tns)} scans in file | {len(z["times"])} in cache | {len(todo)} to add '
          f'({pd.Timestamp(tns[todo[0]], tz="UTC")} .. {pd.Timestamp(tns[todo[-1]], tz="UTC")})' if todo else 'nothing to add')
    if not todo:
        return
    # proof that this binning reproduces cached scans of this file
    pos = {t: j for j, t in enumerate(z['times'])}
    worst = 0.0
    for i in [i for i in np.linspace(0, len(tns) - 1, 60).astype(int) if tns[i] in pos][:8]:
        r = M.bin_scan(src['tb'][i].astype(np.float32), src['lats'][i], src['lons'][i])
        for f in M.FIELDS:
            a, b = r[f].astype(M.DTYPES[f]).astype(float), z[f][pos[tns[i]]].astype(float)
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
    print(f're-binning check on cached scans: max abs difference {worst:.3g}')
    if worst > 1e-3:
        sys.exit('binning does not reproduce the cache; stopping')
    add = {f: [] for f in M.FIELDS}
    for k, i in enumerate(todo):
        r = M.bin_scan(src['tb'][i].astype(np.float32), src['lats'][i], src['lons'][i])
        for f in M.FIELDS:
            add[f].append(r[f].astype(M.DTYPES[f]))
        if k % 100 == 0:
            print(f'  binned {k}/{len(todo)}', flush=True)
    if not BACKUP.exists():
        shutil.copy2(CACHE, BACKUP)
    merged = {'times': np.concatenate([z['times'], tns[todo].astype(np.int64)])}
    for f in M.FIELDS:
        merged[f] = np.concatenate([z[f], np.stack(add[f])])
    o = np.argsort(merged['times'], kind='stable')
    np.savez_compressed(CACHE, signature=z['signature'], **{k: v[o] for k, v in merged.items()})
    print(f'cache now {len(merged["times"])} scans; backup {BACKUP.name}')


if __name__ == '__main__':
    main()

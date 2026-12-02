"""Read Houston LMA day files (RAW_LMA=~/hlma) into the pipeline's LMA cache (WORK/clean/lma), skipping files that fail
gzip's integrity check (incomplete uploads). Run with the Houston environment (see models/houston/README notes in memory):
RELAMPAGO_LMA_FORMAT=hlma RELAMPAGO_LMA_MIN_POINTS=10 RELAMPAGO_CENTER=29.76,-95.37 RELAMPAGO_WORK=~/houston_work
RELAMPAGO_RAW_LMA=~/hlma python -E -P models/houston/cache_lma.py"""
import concurrent.futures as cf, re, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'relampago_final_model'))
import pandas as pd
from relampago import config as C, lma as L


def one(f):
    if subprocess.run(['gzip', '-t', str(f)], capture_output=True).returncode != 0:
        return f.name, None
    day = pd.to_datetime(re.search(r'LYLOUT_(\d{6})', f.name).group(1), format='%y%m%d')
    l, S = L.read_day(day)
    return f.name, len(l)


files = sorted(C.RAW_LMA.glob('LYLOUT_*.nc.gz'))
with cf.ProcessPoolExecutor(8) as ex:
    res = list(ex.map(one, files))
bad = [n for n, k in res if k is None]
print(f'{len(res) - len(bad)} days cached, {sum(k for _, k in res if k):,} flashes; skipped (incomplete): {bad}')

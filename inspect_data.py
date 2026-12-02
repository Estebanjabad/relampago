import os, platform
import numpy as np, pandas as pd

def sec(t): print('\n' + '=' * 10, t, '=' * 10)

sec('ENTORNO')
print('python', platform.python_version(), '| pandas', pd.__version__, '| numpy', np.__version__)
for m in ['lightgbm', 'optuna', 'sklearn', 'xarray']:
    try:
        print(m, getattr(__import__(m), '__version__', '?'))
    except Exception:
        print(m, 'NO INSTALADO')
try:
    cpus = len(os.sched_getaffinity(0))
except Exception:
    cpus = os.cpu_count()
print('CPUs disponibles:', cpus, '| RAM total (GB):', round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1))

sec('ABI')
try:
    import xarray as xr
    ds = xr.open_dataset('abi_tb_relampago_con_enero26.nc')
    print(ds)
    print('time attrs   :', dict(ds.time.attrs))
    print('time encoding:', {k: v for k, v in ds.time.encoding.items() if k in ('units', 'calendar', 'dtype')})
    print('global attrs :', {k: str(v)[:120] for k, v in ds.attrs.items()})
    t = pd.DatetimeIndex(pd.to_datetime(ds.time.values)).sort_values()
    print('\nscans:', len(t), '| unicos:', t.nunique(), '|', t.min(), '->', t.max())
    print('primeros:', [str(x) for x in t[:5]])
    d = pd.Series(t).diff().dt.total_seconds().div(60)
    print('\nDelta entre scans consecutivos (min, redondeado):')
    print(d.round().value_counts().sort_index().head(15).to_string())
    s = pd.Series(d.values, index=t)
    print('\nDelta por mes:')
    print(s.groupby(s.index.to_period('M')).agg(['count', 'median', 'min', 'max']).to_string())
    print('\nMinuto dentro del ciclo de 15 min (fase del scan):')
    print(pd.Series(((t.minute * 60 + t.second) % 900) // 60).value_counts().sort_index().to_string())
except Exception as e:
    print('ABI fallo:', repr(e))

for name, path in [('GLM', 'df_glm_definitive.csv.gz'), ('LMA', 'df_lma_definitive.csv.gz')]:
    sec(name)
    try:
        x = pd.read_csv(path)
        dt = pd.to_datetime(x['datetime'])
        print('filas:', len(x), '| datetime ejemplo:', x['datetime'].iloc[0], '| dtype:', dt.dtype)
        print('rango:', dt.min(), '->', dt.max(), '| hay fracciones de segundo:', bool((dt.dt.microsecond != 0).any()))
        print('flashes por mes:'); print(dt.groupby(dt.dt.strftime('%Y-%m')).size().to_string())
    except Exception as e:
        print(name, 'fallo:', repr(e))

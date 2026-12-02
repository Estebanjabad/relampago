"""ERA5 hourly environment around the RELAMPAGO LMA (29.5-34 S, 67-61 W), 10 Nov 2018 - 17 Apr 2019.
One request per month and dataset; finished files are skipped on re-run. Needs ~/.cdsapirc (CDS API key).
Output: era5/sl_YYYYMM.nc (single levels) and era5/pl_<variable>_YYYYMM.nc (pressure levels, one file per variable).
"""
import calendar
import concurrent.futures as cf
from pathlib import Path

import cdsapi

HERE = Path(__file__).resolve().parent
AREA = [-29.5, -67, -34, -61]          # N, W, S, E
MONTHS = [(2018, 11), (2018, 12), (2019, 1), (2019, 2), (2019, 3), (2019, 4)]
SL = ['convective_available_potential_energy', 'convective_inhibition', 'zero_degree_level', 'total_column_water_vapour',
      'boundary_layer_height', '2m_temperature', '2m_dewpoint_temperature', 'surface_pressure',
      '10m_u_component_of_wind', '10m_v_component_of_wind', 'k_index', 'total_totals_index']
PL = ['temperature', 'specific_humidity', 'u_component_of_wind', 'v_component_of_wind', 'geopotential']
LEVELS = ['925', '850', '700', '600', '500', '400', '300', '200']   # 8 levels, 3-hourly: within the CDS request size limit


def get(kind, y, m, var=None):
    out = HERE / (f'{kind}_{y}{m:02d}.nc' if var is None else f'{kind}_{var}_{y}{m:02d}.nc')
    if out.exists():
        return f'{out.name} exists'
    req = {'product_type': ['reanalysis'], 'year': [str(y)], 'month': [f'{m:02d}'],
           'day': [f'{d:02d}' for d in range(1, calendar.monthrange(y, m)[1] + 1)],
           'time': [f'{h:02d}:00' for h in (range(24) if kind == 'sl' else range(0, 24, 3))], 'area': AREA, 'data_format': 'netcdf', 'download_format': 'unarchived'}
    if kind == 'sl':
        req['variable'] = SL
        ds = 'reanalysis-era5-single-levels'
    else:
        req['variable'] = [var]
        req['pressure_level'] = LEVELS
        ds = 'reanalysis-era5-pressure-levels'
    tmp = out.with_suffix('.part')
    cdsapi.Client(quiet=True).retrieve(ds, req, str(tmp))
    tmp.rename(out)
    return f'{out.name} {out.stat().st_size / 1e6:.0f} MB'


if __name__ == '__main__':
    jobs = [('sl', y, m) for y, m in MONTHS] + [('pl', y, m, v) for y, m in MONTHS for v in PL]
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(get, *j): j for j in jobs}
        for f in cf.as_completed(futs):
            try:
                print('done', f.result(), flush=True)
            except Exception as e:
                print('ERROR', futs[f], repr(e), flush=True)
    print('FINISHED', flush=True)

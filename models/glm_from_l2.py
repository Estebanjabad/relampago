"""Build glm_clean-format rows from the downloaded GLM L2 flash tables (glm_l2/hours/*_flashes.parquet).

Used to add UTC days that are missing from df_glm_definitive (2019-02-11, 2019-03-04). check_day() verifies on a day
that is already in data_clean/glm_clean.parquet that the conversion reproduces it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HOURS = ROOT / 'glm_l2' / 'hours'
CENTER_LAT, CENTER_LON = -31.7, -64.1


def haversine_km(lat, lon):
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    lat0, lon0 = np.radians(CENTER_LAT), np.radians(CENTER_LON)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def day_rows(day, max_km):
    parts = [pd.read_parquet(p) for p in sorted(HOURS.glob(f'{pd.Timestamp(day):%Y%m%d}??_flashes.parquet'))]
    f = pd.concat([p for p in parts if len(p)], ignore_index=True)
    out = pd.DataFrame({
        'time': pd.to_datetime(f.time_start).dt.tz_localize('UTC'),
        'time_end': pd.to_datetime(f.time_end).dt.tz_localize('UTC'),
        'file_start': pd.to_datetime(f.file_start).dt.tz_convert('UTC').astype('datetime64[ns, UTC]'),
        'flash_id': f.flash_id.astype('int64'),
        'flash_lat': f.lat.astype('float64'), 'flash_lon': f.lon.astype('float64')})
    out['distance_km'] = haversine_km(out.flash_lat, out.flash_lon)
    out['distance_km_original'] = out.distance_km
    # L2 flash_area switched from km2 to m2 on 2019-01-29 (same switch the cleaning notebook found); detect per file:
    # GLM flash areas are >= ~50 km2, so a file median above 1e5 can only be m2.
    is_m2 = f.groupby('file_start').area_km2.transform('median').to_numpy() > 1e5
    out['flash_area_km2'] = np.where(is_m2, f.area_km2.astype('float64') / 1e6, f.area_km2.astype('float64'))
    out['flash_area_source_unit'] = np.where(is_m2, 'm2', 'km2')
    out['flash_energy'] = f.energy_J.astype('float64')
    out['n_groups_flash'] = f.n_groups.astype('float64')
    out['duration_s'] = (out.time_end - out.time).dt.total_seconds()
    out['flash_quality_flag'] = f.quality_flag.astype('float64')
    return out[out.distance_km <= max_km].sort_values('time').reset_index(drop=True)


def check_day(day):
    g = pd.read_parquet(ROOT / 'data_clean' / 'glm_clean.parquet')
    ref = g[g.time.dt.floor('D') == pd.Timestamp(day, tz='UTC')].reset_index(drop=True)
    new = day_rows(day, max_km=ref.distance_km.max() + 1)
    m = ref.merge(new, on=['file_start', 'flash_id'], how='outer', suffixes=('', '_new'), indicator=True)
    both = m[m._merge == 'both']
    print(f'{day}: glm_clean {len(ref)} | from L2 (<= {ref.distance_km.max():.0f} km) {len(new)} | matched {len(both)} | '
          f'only clean {(m._merge == "left_only").sum()} | only L2 {(m._merge == "right_only").sum()}')
    for c in ['time', 'time_end']:
        print(f'  {c}: max |diff| {(both[c] - both[c + "_new"]).abs().max()}')
    for c in ['flash_lat', 'flash_lon', 'distance_km', 'flash_area_km2', 'flash_energy', 'n_groups_flash', 'duration_s', 'flash_quality_flag']:
        d = (both[c] - both[c + '_new']).abs()
        print(f'  {c}: max |diff| {d.max():.3g} (rel {(d / both[c].abs().clip(lower=1e-30)).max():.2g})')
    lo = m[m._merge == 'right_only']
    if len(lo):
        print('  L2-only rows: distance range', round(float(lo.distance_km_new.min()), 1), '-', round(float(lo.distance_km_new.max()), 1), '| hours', sorted(lo.time_new.dt.hour.unique().tolist()), '| quality flags', lo.flash_quality_flag_new.value_counts().to_dict())
    return m


if __name__ == '__main__':
    import sys
    for d in sys.argv[1:]:
        check_day(d)

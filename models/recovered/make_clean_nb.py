import nbformat as nbf
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# RELAMPAGO data cleaning (Phase 0 fixes)

Reads the original files and writes cleaned copies to `data_clean/`. **The originals are not modified.**

| problem found in the audit | fix |
|---|---|
| GLM `flash_area` is in km² until 2019‑01‑28 and in m² from 2019‑01‑29 | per row: values > 1e5 are m² → divided by 1e6 (GLM areas are ≥ ~60 km², so the two units never overlap) |
| GLM `datetime` is the start of the 20‑s GLM file, not the flash time | `time` = `datetime` + `flash_time_offset_of_first_event` (and `time_end` with the last‑event offset) |
| GLM `distance_km` disagrees with the flash coordinates by up to 9.5 km for some rows | `distance_km` recomputed (haversine) from `flash_lat/flash_lon` to the LMA centre (−31.7, −64.1) |
| 60 duplicated GLM flashes | dropped |
| LMA `datetime` truncated to whole seconds | `time` = day + `start` (seconds of day, sub‑second precision) |
| LMA silent while GLM is clearly active (outages) | written as `lma_unreliable_periods.csv`: **unreliable** (LMA silent > 10 min while GLM has ≥ 30 flashes ≤ 100 km) and **suspect** (10‑min bins with GLM ≥ 30 and LMA/GLM < 0.3) |
| one ABI scan stamped 2000‑01‑01; ABI `units` attribute says Kelvin but values are °C | `abi_valid_times.csv` lists the good scan times; Tb confirmed to be °C |

Not changed: the LMA file already only contains flashes with ≥ 5 sources; GLM flashes with a single group are absent from the source file (restoring them needs the GLM Level‑2 re‑download).
""")

code(r"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

GLM_PATH = Path('df_glm_definitive.csv.gz')
LMA_PATH = Path('df_lma_definitive.csv.gz')
ABI_PATH = Path('abi_tb_relampago_con_enero26.nc')
OUT = Path('data_clean'); OUT.mkdir(exist_ok=True)
CENTER_LAT, CENTER_LON = -31.7, -64.1
AREA_M2_THRESHOLD = 1e5          # flash_area above this is in m^2

def haversine_km(lat, lon, lat0=CENTER_LAT, lon0=CENTER_LON):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
report = {}
""")

md("## GLM")
code(r"""
glm = pd.read_csv(GLM_PATH)
n0 = len(glm)
glm = glm.drop_duplicates(['flash_id', 'datetime', 'flash_lat', 'flash_lon']).copy()
file_start = pd.to_datetime(glm['datetime'], utc=True)
glm['time'] = file_start + pd.to_timedelta(glm.flash_time_offset_of_first_event, unit='s')
glm['time_end'] = file_start + pd.to_timedelta(glm.flash_time_offset_of_last_event, unit='s')
glm['file_start'] = file_start

in_m2 = glm.flash_area > AREA_M2_THRESHOLD
glm['flash_area_source_unit'] = np.where(in_m2, 'm2', 'km2')
glm['flash_area_km2'] = np.where(in_m2, glm.flash_area / 1e6, glm.flash_area)
glm['distance_km_original'] = glm.distance_km
glm['distance_km'] = haversine_km(glm.flash_lat, glm.flash_lon)
glm['duration_s'] = glm.flash_time_offset_of_last_event - glm.flash_time_offset_of_first_event

glm = (glm[['time', 'time_end', 'file_start', 'flash_id', 'flash_lat', 'flash_lon', 'distance_km', 'distance_km_original',
            'flash_area_km2', 'flash_area_source_unit', 'flash_energy', 'n_groups_flash', 'duration_s', 'flash_quality_flag']]
       .sort_values('time').reset_index(drop=True))

report['glm'] = {'rows_in': n0, 'duplicates_dropped': n0 - len(glm), 'rows_out': len(glm),
                 'area_rows_converted_from_m2': int(in_m2.sum()),
                 'first_m2_time': str(glm.time[glm.flash_area_source_unit == 'm2'].min()),
                 'distance_changed_gt_1km': int((glm.distance_km - glm.distance_km_original).abs().gt(1).sum()),
                 'crossed_100km_cut': int(((glm.distance_km <= 100) != (glm.distance_km_original <= 100)).sum())}
print(json.dumps(report['glm'], indent=1))
print('flash_area_km2 median by source unit:', glm.groupby('flash_area_source_unit').flash_area_km2.median().round(1).to_dict())
print('time - file start (s):', (glm.time - glm.file_start).dt.total_seconds().describe().round(2).to_dict())
assert glm.flash_area_km2.max() < 2e4 and glm.flash_area_km2.min() > 10
glm.to_parquet(OUT / 'glm_clean.parquet', index=False)
""")

md("## LMA")
code(r"""
lma = pd.read_csv(LMA_PATH)
truncated = pd.to_datetime(lma['datetime'], utc=True)
lma['time'] = truncated.dt.normalize() + pd.to_timedelta(lma.start, unit='s')
diff = (lma.time - truncated).dt.total_seconds()
assert diff.between(0, 1).all(), 'start does not match datetime'
lma = (lma.drop(columns=['init_pts', 'fecha', 'hora', 'fecha2', 'datetime', 'day'])
       .rename(columns={'distance': 'distance_km'}).sort_values('time').reset_index(drop=True))
assert np.allclose(haversine_km(lma.ctr_lat, lma.ctr_lon), lma.distance_km, atol=0.01)
report['lma'] = {'rows': len(lma), 'min_n_points': int(lma.n_points.min()), 'share_n_points_lt10': round(float((lma.n_points < 10).mean()), 3)}
print(json.dumps(report['lma'], indent=1))
lma.to_parquet(OUT / 'lma_clean.parquet', index=False)
""")

md("""
## LMA unreliable periods

Detected from the cleaned data (GLM within 100 km). **unreliable** periods should be excluded from training and evaluation. **suspect** periods are listed for inspection; they may also be genuine low‑ratio storms (e.g. far from the LMA), so they are not excluded by default.
""")
code(r"""
g100 = glm.loc[glm.distance_km <= 100, 'time']
lt = lma.time.astype('int64').to_numpy(); gt = np.sort(g100.astype('int64').to_numpy())
rows = []
for i in np.flatnonzero(np.diff(lt) > 10 * 60e9):
    a, b = lt[i], lt[i + 1]
    ng = np.searchsorted(gt, b) - np.searchsorted(gt, a)
    if ng >= 30:
        rows.append(('unreliable', pd.Timestamp(a, tz='UTC'), pd.Timestamp(b, tz='UTC'), int(ng), 0, 'LMA silent > 10 min while GLM active'))
bins = pd.DataFrame({'lma': lma.groupby(lma.time.dt.floor('10min')).size(),
                     'glm': g100.groupby(g100.dt.floor('10min')).size()}).fillna(0)
sus = bins[(bins.glm >= 30) & (bins.lma / bins.glm < 0.3)]
for t, r in sus.iterrows():
    rows.append(('suspect', t, t + pd.Timedelta(minutes=10), int(r.glm), int(r.lma), 'LMA/GLM < 0.3 in a 10-min bin with GLM >= 30'))
bad = pd.DataFrame(rows, columns=['status', 'start', 'end', 'glm_flashes', 'lma_flashes', 'reason']).sort_values('start')
bad.to_csv(OUT / 'lma_unreliable_periods.csv', index=False)
in_study = bad.start >= pd.Timestamp('2018-12-01', tz='UTC')
report['lma_periods'] = bad.groupby('status').size().to_dict()
report['lma_periods_in_study_period'] = bad[in_study].groupby('status').size().to_dict()
print(report['lma_periods'], '| from 2018-12-01 on:', report['lma_periods_in_study_period'])
display(bad[in_study])
""")

md("## ABI")
code(r"""
ds = xr.open_dataset(ABI_PATH)
t = pd.to_datetime(ds.time.values, utc=True)
abi = pd.DataFrame({'position': np.arange(len(t)), 'time': t})
abi['valid'] = (abi.time >= '2018-01-01') & ~abi.time.duplicated()
sample = ds.tb.isel(time=slice(1, None, 200)).values
report['abi'] = {'scans': len(t), 'dropped': abi.loc[~abi.valid, 'time'].astype(str).tolist(),
                 'tb_range_sample': [float(np.nanmin(sample)), float(np.nanmax(sample))],
                 'units_attribute': ds.attrs.get('units'), 'units_actual': 'degC'}
assert report['abi']['tb_range_sample'][1] < 60, 'Tb looks like Kelvin'
ds.close()
abi.to_csv(OUT / 'abi_valid_times.csv', index=False)
print(json.dumps(report['abi'], indent=1))
json.dump(report, open(OUT / 'cleaning_report.json', 'w'), indent=2, default=str)
print('written:', sorted(p.name for p in OUT.iterdir()))
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, '/home/ejabad/RELAMPAGO_data_cleaning.ipynb')

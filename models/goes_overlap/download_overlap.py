"""GOES-16 and GOES-19 GLM flashes over the same region and hours (2025-04-01..06, both satellites at 75.2 W).

Keeps flashes inside BOX (central/northern Argentina, Paraguay, Uruguay, southern Brazil: viewing angles near Cordoba's)
with per-flash L2 statistics, and saves one parquet per (satellite, hour) in OUT.
python -P models/goes_overlap/download_overlap.py [first_day last_day]
"""
import concurrent.futures as cf
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/ejabad/relampago_final_model')
from relampago import glm as G  # noqa: E402

BOX = dict(lat=(-38.0, -20.0), lon=(-70.0, -46.0))
OUT = Path('/home/ejabad/goes_overlap/flashes'); OUT.mkdir(parents=True, exist_ok=True)
D0, D1 = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('2025-04-01', '2025-04-06')


def one_file(key, bucket):
    import xarray as xr
    with xr.open_dataset(io.BytesIO(G._fetch(key, bucket)), engine='h5netcdf') as d:
        if d.sizes.get('number_of_flashes', 0) == 0:
            return None
        la, lo = d.flash_lat.values, d.flash_lon.values
        k = (la >= BOX['lat'][0]) & (la <= BOX['lat'][1]) & (lo >= BOX['lon'][0]) & (lo <= BOX['lon'][1])
        if not k.any():
            return None
        fid = d.flash_id.values[k]
        fs = pd.Timestamp(d.attrs['time_coverage_start'].rstrip('Z'))
        fl = pd.DataFrame({'file_start': fs, 'flash_id': fid, 'time': d.flash_time_offset_of_first_event.values[k],
                           'time_end': d.flash_time_offset_of_last_event.values[k], 'lat': la[k], 'lon': lo[k],
                           'area': d.flash_area.values[k].astype('float64'), 'energy': d.flash_energy.values[k].astype('float64'),
                           'quality': d.flash_quality_flag.values[k]})
        gsel = np.isin(d.group_parent_flash_id.values, fid)
        g = pd.DataFrame({'gid': d.group_id.values[gsel], 'flash_id': d.group_parent_flash_id.values[gsel],
                          'genergy': d.group_energy.values[gsel].astype('float64')})
        esel = np.isin(d.event_parent_group_id.values, g.gid.to_numpy())
        e = pd.DataFrame({'gid': d.event_parent_group_id.values[esel], 'elat': d.event_lat.values[esel],
                          'elon': d.event_lon.values[esel], 'eenergy': d.event_energy.values[esel].astype('float64')})
    e = e.merge(g[['gid', 'flash_id']], on='gid')
    e['pix'] = np.round(e.elat * 1000).astype(np.int64) * 1_000_000 + np.round(e.elon * 1000).astype(np.int64)
    s = e.groupby('flash_id').agg(n_events=('pix', 'size'), n_pix=('pix', 'nunique'), toe=('eenergy', 'sum'),
                                  max_event=('eenergy', 'max'))
    fl = fl.join(g.groupby('flash_id').agg(n_groups=('gid', 'size'), max_group=('genergy', 'max')), on='flash_id').join(s, on='flash_id')
    return fl


def one_hour(sat, hour):
    out = OUT / f'g{sat}_{hour:%Y%m%d%H}.parquet'
    if out.exists():
        return 0
    b = f'https://noaa-goes{sat}.s3.amazonaws.com'
    keys = G.list_keys(f'GLM-L2-LCFA/{hour:%Y}/{hour:%j}/{hour:%H}/', b)
    with cf.ThreadPoolExecutor(6) as ex:
        parts = [p for p in ex.map(lambda k: one_file(k, b), keys) if p is not None]
    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    t.to_parquet(str(out) + '.tmp'); Path(str(out) + '.tmp').rename(out)
    return len(keys)


if __name__ == '__main__':
    hours = pd.date_range(f'{D0} 00:00', f'{D1} 23:00', freq='h')
    jobs = [(s, h) for h in hours for s in (16, 19)]
    t0 = time.time()
    with cf.ProcessPoolExecutor(32) as ex:
        futs = {ex.submit(one_hour, s, h): (s, h) for s, h in jobs}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                f.result()
            except Exception as exc:
                print('FAILED', futs[f], repr(exc)[:200], flush=True)
            if i % 24 == 0:
                print(f'{i}/{len(jobs)} satellite-hours, {(time.time() - t0) / 60:.0f} min', flush=True)
    print('done', flush=True)

"""GLM: download the GOES-East (GOES-16, then GOES-19) GLM L2 LCFA files from NOAA's public AWS archive and clean the flashes.

download(days)   for every UTC hour of the days (plus the hour before each day, for the 10-min history), list the
                 20-s LCFA files, read each in memory and keep the flashes within GLM_KEEP_KM of the centre, with
                 their groups and events. Writes RAW_GLM/<YYYYMMDDHH>_{flashes,groups,events,files}.parquet
                 (files.parquet last: it marks the hour complete, so a re-run skips it). Global files are not kept.
clean_flashes()  all downloaded hours -> one flash table (the thesis' glm_clean.parquet columns):
                 time = first-event time; flash_area in km2 (the L2 files switched to m2 on 2019-01-29; detected per
                 file); distance_km = haversine from the centre; flashes <= GLM_CLEAN_KM.
On the thesis days this reproduces the thesis' GLM flashes exactly (same flashes, times, areas, energies), plus 426
flashes (0.09%) from 20-s files the thesis' GLM table was missing.
"""
import concurrent.futures as cf
import io
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from . import config as C

NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'


def list_keys(prefix, bucket):
    keys, token = [], None
    while True:
        url = f'{bucket}/?list-type=2&prefix={prefix}' + (f'&continuation-token={urllib.request.quote(token)}' if token else '')
        for k in range(6):
            try:
                x = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
                break
            except Exception:
                if k == 5:
                    raise
                time.sleep(3)
        keys += [c.find(NS + 'Key').text for c in x.iter(NS + 'Contents')]
        nt = x.find(NS + 'NextContinuationToken')
        if nt is None:
            return keys
        token = nt.text


def _fetch(key, bucket):
    last = None
    for attempt in range(8):
        try:
            with urllib.request.urlopen(f'{bucket}/{key}', timeout=120) as r:
                return r.read()
        except Exception as exc:          # network resets are common; back off and retry
            last = exc
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f'{key}: {last}')


def _process_file(key, bucket):
    import xarray as xr
    raw = _fetch(key, bucket)
    with xr.open_dataset(io.BytesIO(raw), engine='h5netcdf') as d:
        file_start = pd.Timestamp(d.attrs['time_coverage_start'].rstrip('Z'), tz='UTC')
        n_fl = d.sizes.get('number_of_flashes', 0)
        info = {'key': key, 'file_start': file_start, 'status': 'ok', 'global_flashes': int(n_fl),
                'global_groups': int(d.sizes.get('number_of_groups', 0)), 'global_events': int(d.sizes.get('number_of_events', 0))}
        empty = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        if n_fl == 0:
            return info | {'kept_flashes': 0}, *empty
        flat, flon = d.flash_lat.values, d.flash_lon.values
        keep = C.haversine_km(flat, flon) <= C.GLM_KEEP_KM
        if not keep.any():
            return info | {'kept_flashes': 0}, *empty
        fid = d.flash_id.values[keep]
        fl = pd.DataFrame({'flash_id': fid, 'time_start': d.flash_time_offset_of_first_event.values[keep],
                           'time_end': d.flash_time_offset_of_last_event.values[keep],
                           'lat': flat[keep], 'lon': flon[keep], 'area_km2': d.flash_area.values[keep],
                           'energy_J': d.flash_energy.values[keep], 'quality_flag': d.flash_quality_flag.values[keep]})
        gsel = np.isin(d.group_parent_flash_id.values, fid)
        gid = d.group_id.values[gsel]
        gr = pd.DataFrame({'group_id': gid, 'flash_id': d.group_parent_flash_id.values[gsel],
                           'time': d.group_time_offset.values[gsel], 'lat': d.group_lat.values[gsel],
                           'lon': d.group_lon.values[gsel], 'area_km2': d.group_area.values[gsel],
                           'energy_J': d.group_energy.values[gsel], 'quality_flag': d.group_quality_flag.values[gsel]})
        esel = np.isin(d.event_parent_group_id.values, gid)
        ev = pd.DataFrame({'group_id': d.event_parent_group_id.values[esel], 'time': d.event_time_offset.values[esel],
                           'lat': d.event_lat.values[esel], 'lon': d.event_lon.values[esel],
                           'energy_J': d.event_energy.values[esel]})
    fl['n_groups'] = fl.flash_id.map(gr.groupby('flash_id').size()).fillna(0).astype(int)
    fl['n_events'] = fl.flash_id.map(ev.assign(f=ev.group_id.map(gr.set_index('group_id').flash_id))
                                     .groupby('f').size()).fillna(0).astype(int)
    for t in (fl, gr, ev):
        t.insert(0, 'file_start', file_start)
    return info | {'kept_flashes': len(fl)}, fl, gr, ev


def _process_hour(hour):
    tag = hour.strftime('%Y%m%d%H')
    if (C.RAW_GLM / f'{tag}_files.parquet').exists():
        return tag, 'skipped', 0
    bucket = C.aws(hour)
    keys = list_keys(f'GLM-L2-LCFA/{hour:%Y}/{hour:%j}/{hour:%H}/', bucket)
    if hour + pd.Timedelta(hours=1, minutes=10) > pd.Timestamp.now(tz='UTC'):
        return tag, 'not complete yet', 0        # current or future hour: not marked done, a later run fetches it
    infos, parts = [], {'flashes': [], 'groups': [], 'events': []}

    def one(key):
        try:
            return _process_file(key, bucket)
        except Exception as exc:
            return {'key': key, 'status': f'error: {exc}'[:300]}, None, None, None
    with cf.ThreadPoolExecutor(6) as ex:                   # files are mostly network wait
        for info, fl, gr, ev in ex.map(one, keys):          # map keeps the key order -> deterministic tables
            if fl is not None:
                parts['flashes'].append(fl); parts['groups'].append(gr); parts['events'].append(ev)
            infos.append(info)
    for name, frames in parts.items():
        frames = [f for f in frames if len(f)]
        table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        tmp = C.RAW_GLM / f'.{tag}_{name}.tmp'
        table.to_parquet(tmp, index=False)
        tmp.rename(C.RAW_GLM / f'{tag}_{name}.parquet')
    tmp = C.RAW_GLM / f'.{tag}_files.tmp'
    pd.DataFrame(infos).to_parquet(tmp, index=False)
    tmp.rename(C.RAW_GLM / f'{tag}_files.parquet')
    return tag, 'done', sum(not str(i.get('status', '')).startswith('ok') for i in infos)


def hours_for(days):
    hrs = set()
    for d in days:
        d0 = pd.Timestamp(d, tz='UTC')
        hrs |= set(pd.date_range(d0 - pd.Timedelta(hours=1), d0 + pd.Timedelta(hours=23), freq='h'))
    return sorted(hrs)


def download(days, workers=16):
    C.RAW_GLM.mkdir(parents=True, exist_ok=True)
    hours = [h for h in hours_for(days) if not (C.RAW_GLM / f'{h:%Y%m%d%H}_files.parquet').exists()]
    print(f'GLM: {len(hours)} hours to download ({len(hours_for(days)) - len(hours)} already done)', flush=True)
    t0, n_err = time.time(), 0
    with cf.ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_process_hour, h): h for h in hours}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            try:
                tag, status, errs = fut.result(); n_err += errs
            except Exception as exc:
                print(f'  GLM hour {futs[fut]} FAILED: {exc}', flush=True); continue
            if i % 24 == 0 or i == len(hours):
                el = (time.time() - t0) / 60
                print(f'  GLM {i}/{len(hours)} hours | file errors {n_err} | {el:.0f} min, ~{el / i * (len(hours) - i):.0f} min left',
                      flush=True)
    if n_err:
        print(f'  WARNING: {n_err} GLM files failed; delete their hour files in {C.RAW_GLM} and re-run to retry')


def data_end():
    """End of the last downloaded GLM file (20-s files), or None."""
    hrs = sorted(downloaded_hours())
    for h in reversed(hrs):
        f = pd.read_parquet(C.RAW_GLM / f'{h:%Y%m%d%H}_files.parquet')
        if len(f) and 'file_start' in f and f.file_start.notna().any():
            return pd.Timestamp(f.file_start.max()).tz_convert('UTC') + pd.Timedelta(seconds=20)
    return None


def downloaded_hours():
    return {pd.to_datetime(p.name[:10], format='%Y%m%d%H', utc=True) for p in C.RAW_GLM.glob('*_files.parquet')}


def clean_flashes(days=None):
    """Cleaned GLM flashes of the downloaded hours (optionally only hours belonging to `days` +-1 h)."""
    hrs = sorted(downloaded_hours()) if days is None else [h for h in hours_for(days) if h in downloaded_hours()]
    parts = []
    for h in hrs:
        f = pd.read_parquet(C.RAW_GLM / f'{h:%Y%m%d%H}_flashes.parquet')
        if len(f) and 'flash_id' in f:
            parts.append(f)
    f = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame({
        'time': pd.to_datetime(f.time_start).dt.tz_localize('UTC'),
        'time_end': pd.to_datetime(f.time_end).dt.tz_localize('UTC'),
        'file_start': pd.to_datetime(f.file_start).dt.tz_convert('UTC').astype('datetime64[ns, UTC]'),
        'flash_id': f.flash_id.astype('int64'),
        'flash_lat': f.lat.astype('float64'), 'flash_lon': f.lon.astype('float64')})
    out['distance_km'] = C.haversine_km(out.flash_lat, out.flash_lon)
    # L2 flash_area switched from km2 to m2 on 2019-01-29; GLM flash areas are >= ~50 km2, so a file median > 1e5 is m2
    is_m2 = f.groupby('file_start').area_km2.transform('median').to_numpy() > 1e5
    out['flash_area_km2'] = np.where(is_m2, f.area_km2.astype('float64') / 1e6, f.area_km2.astype('float64'))
    out['flash_energy'] = f.energy_J.astype('float64')
    out['n_groups_flash'] = f.n_groups.astype('float64')
    out['duration_s'] = (out.time_end - out.time).dt.total_seconds()
    out['flash_quality_flag'] = f.quality_flag.astype('float64')
    out = out.drop_duplicates(['file_start', 'flash_id'])
    out = out[out.distance_km <= C.GLM_CLEAN_KM].sort_values('time', kind='stable').reset_index(drop=True)
    from . import goes19
    return goes19.correct_flashes(out)          # GOES-19 flashes -> GOES-16 scale (no-op for GOES-16)


def load_l2_detail(hours):
    """Per-flash L2 statistics and the (flash, GLM pixel) table for the given hours (for the GLM pixel features)."""
    fl, px = [], []
    for h in sorted(hours):
        tag = f'{h:%Y%m%d%H}'
        f = pd.read_parquet(C.RAW_GLM / f'{tag}_flashes.parquet')
        if not len(f) or 'flash_id' not in f:
            continue
        g = pd.read_parquet(C.RAW_GLM / f'{tag}_groups.parquet', columns=['file_start', 'group_id', 'flash_id'])
        e = pd.read_parquet(C.RAW_GLM / f'{tag}_events.parquet', columns=['file_start', 'group_id', 'lat', 'lon', 'energy_J'])
        e = e.merge(g, on=['file_start', 'group_id'], how='inner')
        e['pix'] = (np.round(e.lat * 1000).astype(np.int64) * 1_000_000 + np.round(e.lon * 1000).astype(np.int64))
        s = e.groupby(['file_start', 'flash_id']).agg(n_events=('energy_J', 'size'), n_pix=('pix', 'nunique'),
                                                      toe=('energy_J', 'sum'), max_event_energy=('energy_J', 'max'))
        from . import goes19
        fl.append(goes19.correct_l2(s.reset_index()))
        px.append(e[['file_start', 'flash_id', 'pix']].drop_duplicates())
    return pd.concat(fl, ignore_index=True), pd.concat(px, ignore_index=True)

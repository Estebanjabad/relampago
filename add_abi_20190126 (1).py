#!/usr/bin/env python3
"""Add GOES-16 ABI-L1b-RadF Band 13 scans for 2019-01-26 to a 400x400 NetCDF.

Install: pip install boto3 netCDF4 numpy pyproj
Run: python add_abi_20190126.py --input abi_tb_relampago.nc
The UTC interval 00:00-16:00 includes 00:00-12:52 in either UTC or
America/Argentina/Cordoba. Narrow --start/--end after confirming time zones.
"""
import argparse
from datetime import datetime, timedelta
import hashlib
from pathlib import Path
import re
import tempfile

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import netCDF4 as nc
import numpy as np
from pyproj import CRS, Transformer

BUCKET = 'noaa-goes16'
PRODUCT = 'ABI-L1b-RadF'
FILE_RE = re.compile(r'_s(\d{13,14})_e(\d{13,14})_')


def filename_datetime(stamp):
    # YYYY + day-of-year + HHMMSS + optional tenth of a second
    return datetime.strptime(stamp[:13], '%Y%j%H%M%S').replace(
        microsecond=(int(stamp[13]) * 100000 if len(stamp) > 13 else 0))


def scan_bounds(key):
    m = FILE_RE.search(key)
    return (filename_datetime(m.group(1)), filename_datetime(m.group(2))) if m else None


def list_scans(s3, start, end):
    hour = start.replace(minute=0, second=0, microsecond=0)
    keys = {}
    while hour <= end:
        prefix = f'{PRODUCT}/{hour:%Y}/{hour:%j}/{hour:%H}/'
        for page in s3.get_paginator('list_objects_v2').paginate(Bucket=BUCKET, Prefix=prefix):
            for obj in page.get('Contents', []):
                key = obj['Key']
                if re.search(r'ABI-L1b-RadF-M\dC13_G16_', key) and key.endswith('.nc'):
                    bounds = scan_bounds(key)
                    if bounds and bounds[0] < end and bounds[1] > start:
                        keys[key] = bounds[0]
        hour += timedelta(hours=1)
    return sorted(keys, key=lambda k: (keys[k], k))


def nearest_indices(axis, query):
    # Works for increasing x and decreasing y without assuming evenly spaced coordinates.
    ascending = axis[0] < axis[-1]
    ordered = axis if ascending else axis[::-1]
    hi = np.searchsorted(ordered, query).clip(1, len(axis) - 1)
    lo = hi - 1
    chosen = np.where(np.abs(query - ordered[lo]) <= np.abs(query - ordered[hi]), lo, hi)
    return chosen if ascending else len(axis) - 1 - chosen


def utc_naive_from_file(src, key):
    if 't' in src.variables:
        v = src.variables['t']
        dt = nc.num2date(v[...].item(), v.units, getattr(v, 'calendar', 'standard'))
        return datetime(dt.year, dt.month, dt.day, dt.hour, dt.minute,
                        dt.second, dt.microsecond)
    a, b = scan_bounds(key)
    return a + (b - a) / 2


def sample_scan(local_file, key, target_lats, target_lons):
    with nc.Dataset(local_file) as src:
        projection = src.variables['goes_imager_projection']
        attrs = {name: projection.getncattr(name) for name in projection.ncattrs()}
        crs = CRS.from_cf(attrs)
        transformer = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
        xm, ym = transformer.transform(target_lons, target_lats)
        height = float(attrs['perspective_point_height'])
        xq, yq = xm / height, ym / height
        xaxis = np.asarray(src.variables['x'][:])
        yaxis = np.asarray(src.variables['y'][:])
        valid = np.isfinite(xq) & np.isfinite(yq)
        # Only the small bounding rectangle is read from the source full disk.
        ix = nearest_indices(xaxis, np.where(valid, xq, xaxis[0]))
        iy = nearest_indices(yaxis, np.where(valid, yq, yaxis[0]))
        yy, xx = iy[valid], ix[valid]
        y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
        ix = np.where(valid, ix, x0)
        iy = np.where(valid, iy, y0)
        rad = np.ma.filled(src.variables['Rad'][y0:y1, x0:x1], np.nan)
        dqf = np.ma.filled(src.variables['DQF'][y0:y1, x0:x1], 255)
        rr = rad[iy - y0, ix - x0].astype('float64')
        qq = dqf[iy - y0, ix - x0]
        rr[(~valid) | (qq != 0) | (rr <= 0)] = np.nan
        scalars = [float(src.variables[name][...]) for name in
                   ('planck_fk1', 'planck_fk2', 'planck_bc1', 'planck_bc2')]
        fk1, fk2, bc1, bc2 = scalars
        with np.errstate(invalid='ignore', divide='ignore'):
            tb = ((fk2 / np.log1p(fk1 / rr)) - bc1) / bc2
        return utc_naive_from_file(src, key), (tb - 273.15).astype('float32')


def copy_variable_structure(inp, out, name):
    old = inp.variables[name]
    kwargs = {}
    if '_FillValue' in old.ncattrs():
        kwargs['fill_value'] = old.getncattr('_FillValue')
    if old.dimensions and 'time' in old.dimensions:
        kwargs.update(zlib=True, complevel=2, chunksizes=(1, 400, 400)
                      if len(old.dimensions) == 3 else (1024,))
    new = out.createVariable(name, old.datatype, old.dimensions, **kwargs)
    for attr in old.ncattrs():
        if attr != '_FillValue':
            new.setncattr(attr, old.getncattr(attr))
    return new


def encode_time(dt, time_variable):
    units = time_variable.units
    ns = re.fullmatch(r'(?:nanoseconds|ns)\s+since\s+(.+)', units, re.IGNORECASE)
    if ns:
        epoch = np.datetime64(ns.group(1).strip(), 'ns')
        return int((np.datetime64(dt, 'ns') - epoch).astype('timedelta64[ns]').astype(np.int64))
    return nc.date2num(dt, units, getattr(time_variable, 'calendar', 'standard'))


def write_combined(input_path, output_path, records, target_lats, target_lons):
    with nc.Dataset(input_path) as old, nc.Dataset(output_path, 'w', format='NETCDF4') as out:
        if set(old.variables) != {'time', 'tb', 'lats', 'lons'}:
            raise ValueError('Unexpected variables in existing file; refusing to drop them')
        for dim in old.dimensions.values():
            out.createDimension(dim.name, None if dim.name == 'time' else len(dim))
        out.setncatts({k: old.getncattr(k) for k in old.ncattrs()})
        out.setncattr('units', 'Celsius')
        new_vars = {name: copy_variable_structure(old, out, name) for name in old.variables}
        old_times = old.variables['time'][:]
        if np.ma.is_masked(old_times):
            raise ValueError('Existing time coordinate contains missing values')
        tv = old.variables['time']
        if not hasattr(tv, 'units'):
            raise ValueError('time variable lacks CF units')
        existing_set = set(old_times.tolist())
        combined = [(value, 'old', i) for i, value in enumerate(old_times.tolist())]
        combined += [(value, 'new', (value, path)) for dt, path in records
                     if (value := encode_time(dt, tv)) not in existing_set]
        combined.sort(key=lambda row: row[0])
        for dest_i, (_, origin, index) in enumerate(combined):
            if origin == 'old':
                for name in new_vars:
                    if 'time' in old.variables[name].dimensions:
                        new_vars[name][dest_i] = old.variables[name][index]
            else:
                value, part = index
                new_vars['time'][dest_i] = value
                new_vars['tb'][dest_i] = np.load(part)
                new_vars['lats'][dest_i] = target_lats
                new_vars['lons'][dest_i] = target_lons
            if dest_i % 100 == 0:
                print(f'Writing {dest_i + 1}/{len(combined)}', flush=True)
        # Copy any variables without a time dimension (none in the shown dataset).
        return len(combined) - len(old_times)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('abi_tb_relampago.nc'))
    p.add_argument('--output', type=Path, default=Path('abi_tb_relampago_with_20190126.nc'))
    p.add_argument('--start', default='2019-01-26T00:00:00', help='UTC, inclusive')
    p.add_argument('--end', default='2019-01-26T16:00:00', help='UTC, exclusive')
    p.add_argument('--cache-dir', type=Path, default=Path('abi_20190126_cache'),
                   help='Keep processed scans here so retries skip downloads')
    args = p.parse_args()
    start, end = datetime.fromisoformat(args.start), datetime.fromisoformat(args.end)
    if start.tzinfo or end.tzinfo or not start < end:
        p.error('Use an increasing interval of naive UTC timestamps')
    if args.output.resolve() == args.input.resolve():
        p.error('Output must differ from input to preserve the original')
    with nc.Dataset(args.input) as ds:
        if len(ds.dimensions['y']) != 400 or len(ds.dimensions['x']) != 400:
            raise ValueError('Expected an existing 400x400 grid')
        for grid_index in range(len(ds.dimensions['time'])):
            target_lats = np.ma.filled(ds.variables['lats'][grid_index], np.nan)
            target_lons = np.ma.filled(ds.variables['lons'][grid_index], np.nan)
            if (np.isfinite(target_lats).all() and np.isfinite(target_lons).all()
                    and -90 <= target_lats.min() <= target_lats.max() <= 90
                    and -180 <= target_lons.min() <= target_lons.max() <= 180):
                break
        else:
            raise ValueError('No existing time slice has a valid coordinate grid')
    print(f'Using coordinate grid from time index {grid_index}')
    print('Target grid corners:', (target_lats[0, 0], target_lons[0, 0]),
          (target_lats[-1, -1], target_lons[-1, -1]))
    s3 = boto3.client('s3', config=Config(signature_version=UNSIGNED))
    keys = list_scans(s3, start, end)
    if not keys:
        raise RuntimeError('No GOES-16 Band 13 full-disk files found in interval')
    print(f'Found {len(keys)} scans. Processing into the existing grid.')
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    grid_digest = hashlib.sha256(target_lats.tobytes() + target_lons.tobytes()).hexdigest()[:16]
    records = []
    with tempfile.TemporaryDirectory(prefix='abi_20190126_') as tmp:
        for i, key in enumerate(keys):
            digest = hashlib.sha256((grid_digest + key).encode()).hexdigest()[:24]
            part = args.cache_dir / f'{digest}.npy'
            stamp = args.cache_dir / f'{digest}.txt'
            if part.exists() and stamp.exists():
                dt = datetime.fromisoformat(stamp.read_text().strip())
                print(f'{i + 1}/{len(keys)} cached {dt.isoformat()}', flush=True)
            else:
                raw = Path(tmp) / 'raw.nc'
                s3.download_file(BUCKET, key, str(raw))
                dt, tb = sample_scan(raw, key, target_lats, target_lons)
                raw.unlink()
                if not np.isfinite(tb).any():
                    raise ValueError(f'No valid pixels in {key}; check target coordinates')
                with open(part.with_suffix('.partial'), 'wb') as f:
                    np.save(f, tb)
                part.with_suffix('.partial').replace(part)
                stamp.write_text(dt.isoformat())
                print(f'{i + 1}/{len(keys)} {dt.isoformat()}  {np.isfinite(tb).mean():.1%} valid',
                      flush=True)
            records.append((dt, part))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        partial = args.output.with_name(args.output.name + '.partial')
        try:
            added = write_combined(args.input, partial, records, target_lats, target_lons)
            with nc.Dataset(partial) as check:
                if len(check.dimensions['time']) == 0 or check.variables['tb'].shape[1:] != (400, 400):
                    raise ValueError('Combined output failed dimension validation')
            partial.replace(args.output)
        finally:
            partial.unlink(missing_ok=True)
    print(f'Added {added} scans to {args.output}; original: {args.input}')


if __name__ == '__main__':
    main()

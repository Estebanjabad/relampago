"""Which LMA-active hours had a GOES-16 1-minute mesoscale sector (M1 or M2) over the LMA domain?

For every UTC hour with >= 10 covered minutes of regional LMA 2-min rate >= 10/min (region_lma.parquet), the first
ABI-L1b-RadM C13 file of each sector is read from the public AWS bucket (noaa-goes16) and its lat/lon extent
(geospatial_lat_lon_extent) is compared with the LMA domain box (100 km around the LMA centre). Files are kept in
models/jumps/goes_meso/ (small). Output models/cache/jumps/goes_meso_coverage.csv.
Run: python -P models/jumps/goes_meso_check.py
"""
import re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import netCDF4 as nc
import numpy as np, pandas as pd
import relampago_lib as R

B = 'https://noaa-goes16.s3.amazonaws.com'
DL = Path(__file__).resolve().parent / 'goes_meso'
DLAT = 100 / R.KM_PER_DEG; DLON = DLAT / np.cos(np.radians(R.CENTER_LAT))


def first_key(t, sector):
    pre = f'ABI-L1b-RadM/{t:%Y}/{t.dayofyear:03d}/{t:%H}/OR_ABI-L1b-Rad{sector}-M3C13'
    for _ in range(3):
        try:
            x = urllib.request.urlopen(f'{B}/?list-type=2&prefix={pre}&max-keys=200', timeout=60).read().decode()
            break
        except Exception:
            x = ''
    keys = re.findall(r'<Key>([^<]*)</Key>', x)
    if not keys:   # mode 6 files (from 2019-04-02) use M6
        try:
            x = urllib.request.urlopen(f'{B}/?list-type=2&prefix={pre.replace("-M3C13", "-M6C13")}&max-keys=200', timeout=60).read().decode()
            keys = re.findall(r'<Key>([^<]*)</Key>', x)
        except Exception:
            pass
    return keys


def check(args):
    try:
        return _check(args)
    except Exception as e:
        return dict(hour=args[0], sector=args[1], error=repr(e)[:120])


def _check(args):
    t, sector = args
    keys = first_key(t, sector)
    row = dict(hour=t, sector=sector, n_files=len(keys))
    if not keys:
        return row
    f = DL / Path(keys[len(keys) // 2]).name
    if not f.exists():
        urllib.request.urlretrieve(f'{B}/{keys[len(keys) // 2]}', f)
    row['file'] = str(f)
    return row


def extent(row):
    """read sequentially (netCDF4 is not thread-safe)"""
    if not isinstance(row.get('file'), str):
        return row
    f = row['file']
    try:
        d = nc.Dataset(f)
    except OSError:                      # partial file from an interrupted run: fetch again
        Path(f).unlink(missing_ok=True)
        key = re.search(r'(ABI-L1b-RadM/.*)', '/'.join(['ABI-L1b-RadM', f"{row['hour']:%Y}", f"{row['hour'].dayofyear:03d}",
                                                         f"{row['hour']:%H}", Path(f).name])).group(1)
        urllib.request.urlretrieve(f'{B}/{key}', f)
        d = nc.Dataset(f)
    e = d['geospatial_lat_lon_extent']
    w, ea, s, n = (float(getattr(e, k)) for k in ('geospatial_westbound_longitude', 'geospatial_eastbound_longitude',
                                                   'geospatial_southbound_latitude', 'geospatial_northbound_latitude'))
    d.close()
    lo = (max(w, R.CENTER_LON - DLON), min(ea, R.CENTER_LON + DLON)); la = (max(s, R.CENTER_LAT - DLAT), min(n, R.CENTER_LAT + DLAT))
    frac = max(0, lo[1] - lo[0]) * max(0, la[1] - la[0]) / (4 * DLON * DLAT)
    row.update(west=w, east=ea, south=s, north=n, domain_frac=round(frac, 3))
    return row


def main():
    DL.mkdir(exist_ok=True)
    reg = pd.read_parquet(ROOT / 'models' / 'cache' / 'jumps' / 'region_lma.parquet')
    act = reg[reg.r2 >= 10]
    h = act.time.dt.floor('h').value_counts()
    hours = sorted(h[h >= 10].index)
    print(f'{len(hours)} LMA-active hours', flush=True)
    with ThreadPoolExecutor(32) as ex:
        rows = list(ex.map(check, [(t, s) for t in hours for s in ('M1', 'M2')]))
    rows = [extent(r) for r in rows]
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / 'models' / 'cache' / 'jumps' / 'goes_meso_coverage.csv', index=False)
    cov = D.groupby('hour').domain_frac.max().fillna(0)
    print(f'hours with a sector covering >= 90% of the domain: {(cov >= .9).sum()} of {len(cov)}; >= 50%: {(cov >= .5).sum()}')
    lmah = act.groupby(act.time.dt.floor('h')).size()
    w = lmah.reindex(cov.index)
    print(f'share of LMA-active minutes in fully covered hours: {w[cov >= .9].sum() / w.sum():.2f}')
    day = (cov.index - pd.Timedelta(hours=12)).strftime('%Y-%m-%d')
    print(pd.DataFrame({'hours': cov.groupby(day).size(), 'covered': (cov >= .9).groupby(day).sum()}).to_string())


if __name__ == '__main__':
    main()

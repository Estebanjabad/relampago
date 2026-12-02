"""LMA: download the RELAMPAGO LMA level-2 archives from NASA GHRC and read flashes and station lists.
(RELAMPAGO_LMA_FORMAT=hlma reads Houston LMA flash files LYLOUT_<yymmdd>_*.nc[.gz] from RAW_LMA instead; no download.)

download(days)  RELAMP_LMA_<YYYYMMDD>_level2.tar.gz from GHRC (dataset relampagolma v1, doi 10.5067/RELAMPAGO/LMA/DATA101)
                into RAW_LMA. Needs a free NASA Earthdata account in ~/.netrc:
                    machine urs.earthdata.nasa.gov login <user> password <password>
                (or put the archives in RAW_LMA by hand; .tar or .tar.gz both work).
read_day(day)   one archive -> (flashes, stations):
                flashes: lmatools flash table rows with >= LMA_MIN_POINTS sources and centroid within RADIUS_KM;
                         time = UTC day + 'start'. Reproduces the thesis' LMA flashes exactly.
                stations: one row per 10-min file and LISTED station, parsed from the lma_analysis header stored in
                          each file ('Sta_data' lines). Their number is the LMA network-size input of the model; it is
                          fixed before any flash is located, so it does not leak the truth.
Both are cached as parquet in CLEAN/lma/.
"""
import gzip
import io
import re
import shutil
import subprocess
import tarfile

import numpy as np
import pandas as pd

from . import config as C

COLS = ['area', 'ctr_alt', 'ctr_lat', 'ctr_lon', 'duration', 'flash_id', 'init_alt', 'init_lat', 'init_lon', 'n_points',
        'specific_energy', 'start', 'total_energy', 'volume']
STA = re.compile(r'^Sta_data:\s+(\S)\s+(\S+)\s+\d+\s+\d+\s+\d+\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)', re.M)
FNAME = re.compile(r'_(\d{8})_(\d{6})_(\d{4})\.(?:dat\.)?flash')


def archive(day):
    if C.LMA_FORMAT == 'hlma':
        hits = sorted(C.RAW_LMA.glob(f'LYLOUT_{day:%y%m%d}_*.nc*'))
    else:
        hits = sorted(C.RAW_LMA.glob(f'RELAMP_LMA_{day:%Y%m%d}_level2.tar*'))
    return hits[0] if hits else None


def _read_hlma(path, day):
    """Houston LMA flash-level NetCDF (EOL 619.005, pyxlma DBSCAN flashes: >= 10 sources, >= 6 stations, chi2 <= 1)
    -> (flashes with the thesis' lmatools columns, stations). Only flash variables are read (the event arrays are large).
    Stations: those with a non-zero event fraction that day, listed for every 10-min period of the day (the file has
    no per-10-min station list)."""
    import h5py
    raw = gzip.open(path).read() if str(path).endswith('.gz') else None
    with h5py.File(io.BytesIO(raw) if raw is not None else path, 'r') as f:
        g = lambda k: f[k][()]
        u = f['flash_time_start'].attrs['units']; u = u.decode() if isinstance(u, bytes) else str(u)
        unit, ref = u.split(' since ')                                     # CF time: offsets from a reference time
        scale = {'nanoseconds': 1, 'microseconds': 1e3, 'milliseconds': 1e6, 'seconds': 1e9, 'minutes': 60e9,
                 'hours': 3600e9, 'days': 86400e9}[unit.strip()]
        v = g('flash_time_start')
        ns = v.astype('int64') * int(scale) if v.dtype.kind in 'iu' else np.round(v.astype('float64') * scale).astype('int64')
        t = pd.Timestamp(ref.strip(), tz='UTC') + pd.to_timedelta(ns, unit='ns')
        d0 = pd.Timestamp(f'{day:%Y-%m-%d}', tz='UTC')
        lma = pd.DataFrame({'area': g('flash_area').astype(float), 'ctr_alt': g('flash_center_altitude').astype(float),
                            'ctr_lat': g('flash_center_latitude').astype(float), 'ctr_lon': g('flash_center_longitude').astype(float),
                            'duration': g('flash_duration').astype(float) / 1e9, 'flash_id': g('flash_id').astype('int64'),
                            'init_alt': g('flash_init_altitude').astype(float), 'init_lat': g('flash_init_latitude').astype(float),
                            'init_lon': g('flash_init_longitude').astype(float), 'n_points': g('flash_event_count').astype('int64'),
                            'specific_energy': np.nan, 'start': (t - d0).total_seconds().to_numpy(),
                            'total_energy': g('flash_energy').astype(float) * 1e9, 'volume': g('flash_volume').astype(float)})
        codes = [b''.join(np.atleast_1d(c)).decode() for c in g('station_code')]   # (n_stations, 1) chars
        frac = g('station_event_fraction')
    active = [c for c, v in zip(codes, frac) if v > 0]
    starts = pd.date_range(d0, d0 + pd.Timedelta(hours=23, minutes=50), freq='10min')
    S = pd.DataFrame([{'start': s, 'station': c, 'name': c, 'sources': 0, 'pct': np.nan, 'active': 'A'} for s in starts for c in active],
                     columns=['start', 'station', 'name', 'sources', 'pct', 'active'])
    return lma, S


def download(days):
    C.RAW_LMA.mkdir(parents=True, exist_ok=True)
    if shutil.which('curl') is None:
        raise SystemExit('curl is needed to download the LMA archives (or place them in ' + str(C.RAW_LMA) + ' by hand)')
    cookies = C.RAW_LMA / '.cookies'
    for d in days:
        d = pd.Timestamp(d)
        if archive(d) is not None:
            continue
        name = f'RELAMP_LMA_{d:%Y%m%d}_level2.tar.gz'
        tmp = C.RAW_LMA / (name + '.part')
        r = subprocess.run(['curl', '-s', '-n', '-L', '-c', str(cookies), '-b', str(cookies), '--retry', '5',
                            '-o', str(tmp), '-w', '%{http_code}', f'{C.GHRC}/{name}'], capture_output=True, text=True)
        code = r.stdout.strip()
        if code == '200' and tarfile.is_tarfile(tmp):
            tmp.rename(C.RAW_LMA / name)
            print(f'  LMA {name} ({(C.RAW_LMA / name).stat().st_size / 1e6:.0f} MB)', flush=True)
        else:
            tmp.unlink(missing_ok=True)
            hint = ' (login failed: check ~/.netrc for urs.earthdata.nasa.gov)' if code in ('401', '403') else ''
            print(f'  LMA {name}: not downloaded, HTTP {code}{hint}', flush=True)


def read_day(day):
    day = pd.Timestamp(day)
    out = C.CLEAN / 'lma'
    ff, fs = out / f'{day:%Y%m%d}_flashes.parquet', out / f'{day:%Y%m%d}_stations.parquet'
    if ff.exists() and fs.exists():
        return pd.read_parquet(ff), pd.read_parquet(fs)
    path = archive(day)
    if path is None:
        return None, None
    import h5py
    rows, sta = [], []
    d0 = pd.Timestamp(f'{day:%Y-%m-%d}', tz='UTC')
    if C.LMA_FORMAT == 'hlma':
        lma, S = _read_hlma(path, day)
        return _finish(lma, S, d0, out, ff, fs)
    with tarfile.open(path) as t:
        for m in t:
            if not (m.isfile() and m.name.endswith(('.h5', '.hdf5', '.h5.gz'))):
                continue
            raw = t.extractfile(m).read()
            if m.name.endswith('.gz'):
                raw = gzip.decompress(raw)
            with h5py.File(io.BytesIO(raw), 'r') as f:
                good = None
                if C.LMA_CHI2_MAX is not None and 'events' in f:     # recount sources under a stricter quality rule
                    ev = np.concatenate([e[()] for e in f['events'].values()])
                    ok = (ev['chi2'] <= C.LMA_CHI2_MAX) & (ev['stations'] >= 6)
                    good = pd.Series(ev['flash_id'][ok]).value_counts()
                for _, ds in f['flashes'].items():
                    a = ds[()]
                    if len(a):
                        df = pd.DataFrame({c: a[c] for c in COLS})
                        if good is not None:
                            df['n_points'] = df.flash_id.map(good).fillna(0).astype('int64')
                        rows.append(df)
                hit = FNAME.search(m.name)
                if hit and 'events' in f:
                    h = list(f['events'].values())[0].attrs['header']
                    h = h.decode() if isinstance(h, bytes) else str(h)
                    start = pd.Timestamp(f'{hit.group(1)} {hit.group(2)}', tz='UTC').floor('min')
                    for sid, name, src, pct, ppm, act in STA.findall(h):
                        sta.append({'start': start, 'station': sid, 'name': name, 'sources': int(src), 'pct': float(pct),
                                    'active': act})
    lma = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame({c: [] for c in COLS})
    S = pd.DataFrame(sta, columns=['start', 'station', 'name', 'sources', 'pct', 'active'])
    return _finish(lma, S, d0, out, ff, fs)


def _finish(lma, S, d0, out, ff, fs):
    for c in COLS:
        lma[c] = lma[c].astype('int64' if c in ('flash_id', 'n_points') else 'float64')
    lma['distance_km'] = C.haversine_km(lma.ctr_lat, lma.ctr_lon)
    lma['time'] = d0 + pd.to_timedelta(lma.start, unit='s')
    lma = lma[(lma.n_points >= C.LMA_MIN_POINTS) & (lma.distance_km <= C.RADIUS_KM)]
    lma = lma.sort_values('time', kind='stable').reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    lma.to_parquet(ff, index=False); S.to_parquet(fs, index=False)
    return lma, S


def load(days):
    """LMA flashes and station lists of the days that have an archive; also returns the days without one."""
    fl, st, missing = [], [], []
    for d in days:
        a, b = read_day(d)
        if a is None:
            missing.append(pd.Timestamp(d)); continue
        fl.append(a); st.append(b)
    if not fl:
        return None, None, missing
    lma = pd.concat(fl, ignore_index=True).sort_values('time', kind='stable').reset_index(drop=True)
    return lma, pd.concat(st, ignore_index=True), missing


def network_per_minute(times, stations):
    """net_nst_1h = stations listed in the minute's 10-min file; net_nst_day = median over the UTC day's files.
    Minutes without a file take the day value. With no station lists (no LMA): the full network (10 stations)."""
    times = pd.Series(pd.DatetimeIndex(times))
    if stations is None or not len(stations):
        return pd.DataFrame({k: np.full(len(times), v) for k, v in C.FULL_NETWORK.items()})
    F = stations.groupby('start').station.size().rename('n').reset_index()
    F['day'] = F.start.dt.strftime('%Y%m%d')
    dayv = F.groupby('day').n.median()
    f = F.set_index('start').n.reindex(times.dt.floor('10min')).to_numpy(float)
    d = times.dt.strftime('%Y%m%d').map(dayv).to_numpy(float)
    return pd.DataFrame({'net_nst_1h': np.where(np.isfinite(f), f, d), 'net_nst_day': d})


def detect_outages(glm, lma):
    """The thesis' cleaning rule: 'unreliable' = LMA silent > 10 min while GLM has >= 30 flashes within RADIUS_KM."""
    g100 = glm.loc[glm.distance_km <= C.RADIUS_KM, 'time']
    lt = lma.time.astype('int64').to_numpy(); gt = np.sort(g100.astype('int64').to_numpy())
    rows = []
    for i in np.flatnonzero(np.diff(lt) > 10 * 60e9):
        a, b = lt[i], lt[i + 1]
        ng = np.searchsorted(gt, b) - np.searchsorted(gt, a)
        if ng >= 30:
            rows.append(('unreliable', pd.Timestamp(a, tz='UTC'), pd.Timestamp(b, tz='UTC'), int(ng), 0,
                         'LMA silent > 10 min while GLM active'))
    return pd.DataFrame(rows, columns=['status', 'start', 'end', 'glm_flashes', 'lma_flashes', 'reason'])

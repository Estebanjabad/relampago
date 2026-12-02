#!/usr/bin/env python3
"""Shrink RMA1 hourly radar tars (EOL dataset 553.022) to the small part the RELAMPAGO model uses. Runs on YOUR computer.

Each ~660 MB hourly tar becomes a ~3-10 MB rma1_small_<YYYYMMDD>_<HH>.tar: full volume scans only, 4 fields
(DBZH, ZDR, KDP, RHOHV), gates out to 175 km with >= 5 dBZ, 8-bit values (rounded down, so every threshold the processing
uses selects exactly the same gates). Upload the small files to ~/rma1/small/ on the cluster.

Requirements: Python 3.8+ with numpy and netCDF4   ->   pip install numpy netCDF4

Simplest use: put this script in a folder, create links.txt next to it, paste the EOL e-mails (or just their links) into
links.txt, and run
    python rma1_reduce.py
It downloads every hourly tar of every order link it finds in links.txt, shrinks it, deletes the big file, and writes the
small files to the folder 'small' next to the script. Run it again whenever you add links: finished hours are skipped.

Other uses:
    python rma1_reduce.py <folder or tar> [...]      shrink tars you already downloaded (e.g. your Downloads folder)
    add --keep                                       keep the big tars after shrinking
"""
import io
import re
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import netCDF4 as nc
import numpy as np

MAX_RANGE_KM = 175.0        # radar -> farthest corner of the 200x200 km box around the LMA centre is ~168 km
FIELDS = [  # (output name, candidate input names, scale, offset, dtype)
    ('DBZH', ('DBZH', 'TH'), 0.5, 4.5, 'u1'),         # 5 .. 132 dBZ in 0.5 dB steps (0 = missing)
    ('ZDR', ('ZDR', 'TDR'), 0.1, 0.0, 'i1'),          # -12.7 .. 12.7 dB
    ('KDP', ('KDP',), 0.05, 0.0, 'i1'),               # -6.35 .. 6.35 deg/km (0.75 threshold on the grid)
    ('RHOHV', ('RHOHV',), 0.004, 0.0, 'u1'),          # 0 .. 1.02
]
COPY_1D = ['time', 'range', 'elevation', 'azimuth', 'sweep_start_ray_index', 'sweep_end_ray_index', 'fixed_angle']
COPY_0D = ['latitude', 'longitude', 'altitude']


def field2d(d, name, nr):
    """A radar field as a float (time, range[:nr]) array. Handles both CfRadial layouts: the usual 2-D (time, range) one
    and the ragged one (n_gates_vary = true), where the field is 1-D over n_points and each ray has its own gate count."""
    v = d[name]
    if v.ndim == 2:
        return np.ma.filled(v[:, :nr].astype('float32'), np.nan)
    flat = np.ma.filled(v[:].astype('float32'), np.nan)
    start = np.asarray(d['ray_start_index'][:], dtype=np.int64)
    ngates = np.minimum(np.asarray(d['ray_n_gates'][:], dtype=np.int64), nr)
    out = np.full((len(start), nr), np.nan, dtype='float32')
    for i, (s0, n) in enumerate(zip(start, ngates)):
        out[i, :n] = flat[s0:s0 + n]
    return out


def reduce_volume(src_bytes):
    """Return the bytes of a reduced netCDF file, or None if this is not a full volume scan."""
    with tempfile.TemporaryDirectory() as tmp:
        p_in, p_out = Path(tmp) / 'in.nc', Path(tmp) / 'out.nc'
        p_in.write_bytes(src_bytes)
        d = nc.Dataset(p_in)
        if len(d.dimensions['sweep']) < 10 or not any(v in d.variables for v in ('DBZH', 'TH')):
            d.close()
            return None
        rng = d['range'][:]
        nr = int(np.searchsorted(rng / 1000.0, MAX_RANGE_KM, side='right'))
        o = nc.Dataset(p_out, 'w', format='NETCDF4')
        o.createDimension('time', len(d.dimensions['time'])); o.createDimension('range', nr)
        o.createDimension('sweep', len(d.dimensions['sweep']))
        for name in COPY_1D + COPY_0D:
            if name not in d.variables:
                continue
            v = d[name]
            dims = tuple('range' if x == 'range' else x for x in v.dimensions)
            w = o.createVariable(name, v.dtype, dims, zlib=True)
            w.setncatts({k: v.getncattr(k) for k in v.ncattrs() if k != '_FillValue'})
            w[...] = v[:nr] if name == 'range' else v[...]
        zname = next(n for n in ('DBZH', 'TH') if n in d.variables)
        Z = field2d(d, zname, nr)
        echo = np.isfinite(Z) & (Z >= 5)
        for out, names, scale, offset, dt in FIELDS:
            name = next((n for n in names if n in d.variables), None)
            if name is None:
                continue
            a = Z if name == zname else field2d(d, name, nr)
            info = np.iinfo(dt)
            fill = info.min if dt == 'i1' else 0
            q = np.floor((a - offset) / scale + 1e-4)   # floor: decoded >= t exactly when value >= t (t on the grid)
            lo = info.min + 1 if dt == 'i1' else 1
            q = np.clip(q, lo, info.max)
            q = np.where(echo & np.isfinite(a), q, fill).astype(dt)
            w = o.createVariable(out, dt, ('time', 'range'), zlib=True, complevel=9, fill_value=fill)
            w.scale_factor = scale; w.add_offset = offset
            w.set_auto_maskandscale(False); w[...] = q
        d.close(); o.close()
        return p_out.read_bytes()


def reduce_tar(tar_path, outdir):
    m = re.search(r'(\d{8})_(\d{2})\.tar', Path(tar_path).name)
    out = Path(outdir) / f'rma1_small_{m.group(1)}_{m.group(2)}.tar'
    if out.exists():
        print(f'{out.name} exists, skipped'); return out
    n = 0; part = out.with_suffix('.part')
    try:
        with tarfile.open(tar_path) as t, tarfile.open(part, 'w') as o:
            for mem in t:
                if not (mem.isfile() and mem.name.endswith('_SUR.nc')):
                    continue
                b = reduce_volume(t.extractfile(mem).read())
                if b is None:
                    continue
                ti = tarfile.TarInfo(Path(mem.name).name); ti.size = len(b); ti.mtime = mem.mtime
                o.addfile(ti, io.BytesIO(b)); n += 1
    except BaseException:
        part.unlink(missing_ok=True)    # never leave a half-written file behind
        raise
    part.rename(out)
    print(f'{Path(tar_path).name}: {n} volumes -> {out.name} ({out.stat().st_size / 1e6:.1f} MB, '
          f'from {Path(tar_path).stat().st_size / 1e6:.0f} MB)', flush=True)
    return out


HERE = Path(__file__).resolve().parent
OUT = HERE / 'small'
HOUR = re.compile(r'rma1_cfrad_(\d{8})_(\d{2})\.tar')


def small_name(name):
    m = HOUR.search(name)
    return OUT / f'rma1_small_{m.group(1)}_{m.group(2)}.tar'


def order_files(url, depth=0):
    """Hourly tar URLs on an EOL order page (follows sub-folders of the order one level deep)."""
    from urllib.parse import urljoin
    html = urllib.request.urlopen(url, timeout=120).read().decode('utf-8', 'replace')
    found = []
    for href in sorted(set(re.findall(r'href=["\']([^"\'#?]+)["\']', html))):
        full = urljoin(url if url.endswith('/') else url + '/', href)
        if HOUR.search(href):
            found.append(full)
        elif depth == 0 and href.endswith('/') and full.startswith(url.rstrip('/') + '/') and full != url:
            found += order_files(full, depth + 1)
    return sorted(set(found))


def download(u, dest):
    part = dest.with_name(dest.name + '.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(u, timeout=300) as r, open(part, 'wb') as f:
                while True:
                    chunk = r.read(8 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            part.rename(dest)
            return True
        except Exception as e:      # network hiccup: retry
            print(f'  download failed ({e}); retry {attempt + 1}/3', flush=True)
    part.unlink(missing_ok=True)
    return False


def from_links(keep):
    lf = HERE / 'links.txt'
    if not lf.exists():
        lf.write_text('Paste the EOL order e-mails or links here, then save and run: python rma1_reduce.py\n')
        print(f'Created {lf}. Paste the EOL e-mails/links into it, save, and run the script again.'); return
    urls = list(dict.fromkeys(re.findall(r'https?://[^\s<>"\']+', lf.read_text(errors='replace'))))
    urls = [u.rstrip('.,;)>') for u in urls if 'eol.ucar.edu' in u]
    print(f'{len(urls)} EOL links in links.txt')
    done = failed = 0
    for url in urls:
        if HOUR.search(url):
            files = [url]
        else:
            try:
                files = order_files(url)
            except Exception as e:
                print(f'could not open {url}: {e}'); failed += 1; continue
            print(f'{url}: {len(files)} hourly files')
        for u in files:
            name = u.rsplit('/', 1)[1]
            if small_name(name).exists():
                continue
            big = HERE / name
            if not big.exists():
                print(f'downloading {name} ...', flush=True)
                if not download(u, big):
                    failed += 1; continue
            try:
                reduce_tar(big, OUT); done += 1
            except Exception as e:
                print(f'  {name}: could not shrink ({e}); deleting it so the next run downloads it again')
                failed += 1
                big.unlink(missing_ok=True); continue
            if not keep:
                big.unlink()
    n = len(list(OUT.glob('rma1_small_*.tar')))
    print(f'\nfinished: {done} new small files, {failed} problems; the folder {OUT} now has {n} files to upload')


def main(argv):
    keep = '--keep' in argv; argv = [a for a in argv if a != '--keep']
    OUT.mkdir(exist_ok=True)
    if not argv:
        return from_links(keep)
    tars = []
    for a in argv:
        p = Path(a)
        tars += sorted(p.glob('rma1_cfrad_*.tar')) if p.is_dir() else [p]
    for t in tars:
        try:
            reduce_tar(t, OUT)
        except Exception as e:
            print(f'{t.name}: could not shrink ({e})')


if __name__ == '__main__':
    main(sys.argv[1:])

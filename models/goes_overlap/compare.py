"""Compare GOES-16 and GOES-19 GLM flashes on the same storms (output of download_overlap.py).

Match: mutual nearest neighbours in (x km, y km, 20 km per second of start time), distance <= 20.
Reports: flash counts per satellite, share of each satellite's flashes found by the other (relative detection, by
energy), and for matched pairs the GOES-19 / GOES-16 ratio of each flash property. Writes pairs + quantile tables.
python -P models/goes_overlap/compare.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

D = Path('/home/ejabad/goes_overlap')
LAT0, LON0 = -29.0, -58.0
SUB_LON = -75.2


def load(sat):
    t = pd.concat([pd.read_parquet(p) for p in sorted((D / 'flashes').glob(f'g{sat}_*.parquet'))
                   if p.stat().st_size > 1000], ignore_index=True)
    t = t.drop_duplicates(['file_start', 'flash_id'])
    # flash_area is m2 in 2025 for both satellites; check
    t['area_km2'] = t.area / 1e6 if t.area.median() > 1e5 else t.area
    t['dur_s'] = (t.time_end - t.time).dt.total_seconds()
    t['ts'] = (t.time - pd.Timestamp('2025-04-01')).dt.total_seconds()
    t['x'] = (t.lon - LON0) * 111.2 * np.cos(np.radians(LAT0)); t['y'] = (t.lat - LAT0) * 111.2
    la, lo = np.radians(t.lat), np.radians(t.lon - SUB_LON)
    t['arc_deg'] = np.degrees(np.arccos(np.cos(la) * np.cos(lo)))
    return t.reset_index(drop=True)


a, b = load(16), load(19)
print(f'flashes in the box: GOES-16 {len(a):,} | GOES-19 {len(b):,} | ratio 19/16 {len(b) / len(a):.3f}')
pa = np.c_[a.x, a.y, a.ts * 20]; pb = np.c_[b.x, b.y, b.ts * 20]
da, ia = cKDTree(pb).query(pa, distance_upper_bound=20)
db, ib = cKDTree(pa).query(pb, distance_upper_bound=20)
mut = np.isfinite(da) & (ib[np.clip(ia, 0, len(b) - 1)] == np.arange(len(a)))
a['matched'] = np.isfinite(da); b['matched'] = np.isfinite(db)
print(f'GOES-16 flashes with a GOES-19 flash nearby: {a.matched.mean():.3f} | GOES-19 with GOES-16 nearby: {b.matched.mean():.3f}'
      f' | mutual pairs {mut.sum():,}')
P = a[mut].reset_index(drop=True).join(b.iloc[ia[mut]].reset_index(drop=True), lsuffix='_16', rsuffix='_19')
P['dt_ms'] = (P.ts_19 - P.ts_16) * 1000; P['dd_km'] = np.hypot(P.x_19 - P.x_16, P.y_19 - P.y_16)
print(f'pairs: |dt| median {P.dt_ms.abs().median():.1f} ms, distance median {P.dd_km.median():.2f} km')

props = ['energy', 'area_km2', 'n_groups', 'n_events', 'n_pix', 'toe', 'max_event', 'max_group', 'dur_s']
rows = []
for c in props:
    r = np.log(P[c + '_19'].clip(lower=1e-30)) - np.log(P[c + '_16'].clip(lower=1e-30)) if c != 'dur_s' else None
    if c == 'dur_s':
        d = P.dur_s_19 - P.dur_s_16
        rows.append((c, 'difference s', d.median(), d.quantile(.25), d.quantile(.75), a[c].median(), b[c].median()))
    else:
        rows.append((c, 'ratio 19/16', np.exp(r.median()), np.exp(r.quantile(.25)), np.exp(r.quantile(.75)), a[c].median(), b[c].median()))
R = pd.DataFrame(rows, columns=['property', 'kind', 'median', 'q25', 'q75', 'all G16 median', 'all G19 median'])
print('\nsame flash, GOES-19 vs GOES-16:'); print(R.to_string(index=False, float_format=lambda v: f'{v:.3g}'))

# relative detection by flash energy (each satellite's own energy, deciles of GOES-16)
q = np.quantile(a.energy, np.linspace(0, 1, 11))
a['ebin'] = np.clip(np.searchsorted(q, a.energy, side='right') - 1, 0, 9)
print('\nshare of GOES-16 flashes also seen by GOES-19, by GOES-16 energy decile:')
print(a.groupby('ebin').agg(energy_fJ=('energy', lambda s: s.median() * 1e15), share=('matched', 'mean')).round(3).T.to_string())
b['ebin'] = np.clip(np.searchsorted(np.quantile(b.energy, np.linspace(0, 1, 11)), b.energy, side='right') - 1, 0, 9)
print('share of GOES-19 flashes also seen by GOES-16, by GOES-19 energy decile:')
print(b.groupby('ebin').agg(energy_fJ=('energy', lambda s: s.median() * 1e15), share=('matched', 'mean')).round(3).T.to_string())
# by viewing geometry
for t, n in ((a, 'G16'), (b, 'G19')):
    t['arc_bin'] = pd.cut(t.arc_deg, [0, 28, 32, 36, 40, 90])
print('\nflash counts by angular distance from the sub-satellite point (Cordoba ~33.4 deg):')
print(pd.DataFrame({'G16': a.groupby('arc_bin', observed=False).size(), 'G19': b.groupby('arc_bin', observed=False).size()})
      .assign(ratio=lambda d: d.G19 / d.G16).round(3).to_string())
P['arc_bin'] = pd.cut(P.arc_deg_16, [0, 28, 32, 36, 40, 90])
print('energy ratio 19/16 of the same flash by angular distance:')
print(P.groupby('arc_bin', observed=False).apply(lambda g: np.exp(np.median(np.log(g.energy_19 / g.energy_16)))).round(3).to_string())
# hourly counts (storm-to-storm stability of the ratio)
h = pd.DataFrame({'G16': a.groupby(a.time.dt.floor('h')).size(), 'G19': b.groupby(b.time.dt.floor('h')).size()}).fillna(0)
h = h[h.G16 >= 200]; r = h.G19 / h.G16
print(f'\nhours with >= 200 GOES-16 flashes: {len(h)} | count ratio 19/16 median {r.median():.3f} [{r.quantile(.1):.3f}, {r.quantile(.9):.3f}]')
P.drop(columns=['arc_bin', 'arc_bin_16', 'arc_bin_19'], errors='ignore').to_parquet(D / 'pairs.parquet')
qs = np.linspace(0.01, 0.99, 99)
pd.DataFrame({'q': qs, **{f'{c}_16': np.quantile(a[c].dropna(), qs) for c in props},
              **{f'{c}_19': np.quantile(b[c].dropna(), qs) for c in props}}).to_parquet(D / 'quantiles.parquet')
print('-> pairs.parquet, quantiles.parquet')

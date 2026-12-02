"""Features from the extra ABI channels (results_gridded/abi_extra_cell_cache.npz, built by abi_extra/build_extra_cache.py).

Physical meaning:
  wvir  = C08 - C13 (6.2 um water vapour minus 10.3 um window). Above -2 K / above 0 K = cloud top at or above the
          tropopause: overshooting tops, i.e. the strongest updrafts.
  d0713 = C07 - C13 over ice tops (<= -40 C). By day, 3.9 um includes reflected sunlight; small ice crystals (strong
          updrafts) reflect more, so larger values. At night ~0. Always use together with solar zenith.
  d1114 = C11 - C14 over ice tops (ice phase / particle size).
  d1315 = C13 - C15 over ice tops (split window: ~0 for thick deep tops, larger for thin anvil cirrus).

regional(T)     per minute, latest scan <= MAX_ABI_AGE_MIN old (same rule as relampago_lib._abi_features)
footprint(O)    per storm-object minute, over the object's footprint (same footprint as relampago_objects._abi_footprint)
at_points(...)  per point (e.g. GLM flash), 3x3 cells around it
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402

EXTRA = ROOT / 'results_gridded' / 'abi_extra_cell_cache.npz'
MIN = 60_000_000_000
MIN_COLD = 20          # cold pixels needed before a mean over cold pixels is reported


def load():
    z = np.load(EXTRA)
    keep = z['have']
    return z['times'][keep], {k: z[k][keep].astype(float) for k in z.files if k not in ('times', 'have')}


def _scan_pos(st, t_ns):
    pos = np.searchsorted(st, t_ns, side='right') - 1
    age = (t_ns - st[np.clip(pos, 0, None)]) / MIN
    return np.clip(pos, 0, None), (pos >= 0) & (age <= R.MAX_ABI_AGE_MIN)


def _summ(f, sel=None):
    """Summaries over a set of cells (sel: boolean NBxNB mask or None = all) for each scan; arrays (n_scans,)."""
    def s(k):
        a = f[k] if sel is None else f[k][:, sel]
        return a.reshape(len(a), -1)
    npx = s('n_px').sum(1); cold = s('n_cold').sum(1)
    out = {'ot2_px': s('n_wvirm2').sum(1), 'ot0_px': s('n_wvir0').sum(1),
           'max_wvir': np.fmax.reduce(np.where(np.isnan(s('max_wvir')), -np.inf, s('max_wvir')), axis=1),
           'min_c08': np.fmin.reduce(s('min_c08'), axis=1)}
    out['max_wvir'][~np.isfinite(out['max_wvir'])] = np.nan
    for k in ('d0713', 'd1114', 'd1315'):
        out[k] = np.where(cold >= MIN_COLD, s('sum_' + k).sum(1) / np.maximum(cold, 1), np.nan)
    out['ot2_frac_cold'] = np.where(cold >= MIN_COLD, out['ot2_px'] / np.maximum(cold, 1), np.nan)
    out['n_px'] = npx
    return out


def regional(T):
    st, f = load()
    sc = pd.DataFrame(_summ(f))
    sc['log_ot2_px'] = np.log1p(sc.ot2_px); sc['log_ot0_px'] = np.log1p(sc.ot0_px)
    gap = np.r_[np.inf, np.diff(st) / MIN]; okd = (gap >= 9) & (gap <= 20)
    for c in ('log_ot2_px', 'max_wvir', 'd0713'):
        d = sc[c].diff().to_numpy(); d[~okd] = np.nan; sc['d_' + c] = d
    cols = ['log_ot2_px', 'log_ot0_px', 'max_wvir', 'min_c08', 'd0713', 'd1114', 'd1315', 'ot2_frac_cold',
            'd_log_ot2_px', 'd_max_wvir', 'd_d0713']
    m_end = T.time.astype('int64').to_numpy() + MIN
    p, ok = _scan_pos(st, m_end)
    out = sc[cols].iloc[p].reset_index(drop=True).add_prefix('x_')
    out[~ok] = np.nan
    out.index = T.index
    return out


def footprint(O):
    st, f = load()
    centers = -R.RADIUS_KM + (np.arange(R.NB) + 0.5) * R.BASE_CELL_KM
    CY, CX = np.meshgrid(centers, centers, indexing='ij')
    p, ok = _scan_pos(st, O.time_ns.to_numpy() + MIN)
    rad = np.clip(O.spread_km.to_numpy() * 1.5, 10, 40); cx, cy = O.cx.to_numpy(), O.cy.to_numpy()
    cols = ['fpx_max_wvir', 'fpx_ot2_px', 'fpx_ot2_frac', 'fpx_d0713', 'fpx_d1114', 'fpx_d1315', 'fpx_min_c08', 'fpx_d_max_wvir']
    out = np.full((len(O), len(cols)), np.nan)
    mw = np.where(np.isnan(f['max_wvir']), -np.inf, f['max_wvir'])
    for i in np.flatnonzero(ok):
        fp = (CX - cx[i]) ** 2 + (CY - cy[i]) ** 2 <= rad[i] ** 2
        if not fp.any():
            continue
        k = p[i]
        if f['n_px'][k][fp].sum() == 0:
            continue
        cold = f['n_cold'][k][fp].sum()
        mx = mw[k][fp].max()
        out[i, 0] = mx if np.isfinite(mx) else np.nan
        out[i, 1] = np.log1p(f['n_wvirm2'][k][fp].sum())
        if cold >= MIN_COLD:
            out[i, 2] = f['n_wvirm2'][k][fp].sum() / cold
            out[i, 3] = f['sum_d0713'][k][fp].sum() / cold
            out[i, 4] = f['sum_d1114'][k][fp].sum() / cold
            out[i, 5] = f['sum_d1315'][k][fp].sum() / cold
        out[i, 6] = np.nanmin(f['min_c08'][k][fp]) if np.isfinite(f['min_c08'][k][fp]).any() else np.nan
        if k > 0 and 9 <= (st[k] - st[k - 1]) / MIN <= 20:
            mp = mw[k - 1][fp].max()
            if np.isfinite(mp) and np.isfinite(out[i, 0]):
                out[i, 7] = out[i, 0] - mp
    return pd.DataFrame(out, columns=cols, index=O.index)


def at_points(t_ns, lat, lon):
    """3x3 cells around each point, latest scan."""
    st, f = load()
    p, ok = _scan_pos(st, np.asarray(t_ns))
    iy, ix = R._xy_cell(lat, lon)
    pad = lambda a, v: np.pad(a, ((0, 0), (1, 1), (1, 1)), constant_values=v)
    mw = pad(np.where(np.isnan(f['max_wvir']), -np.inf, f['max_wvir']), -np.inf)
    ot, cold = pad(f['n_wvirm2'], 0), pad(f['n_cold'], 0)
    s07, s15 = pad(f['sum_d0713'], 0), pad(f['sum_d1315'], 0)
    W = [(a, b) for a in (0, 1, 2) for b in (0, 1, 2)]
    g = lambda A: [A[p, iy + a, ix + b] for a, b in W]
    mx = np.max(g(mw), axis=0); c = np.sum(g(cold), axis=0)
    out = {'px_max_wvir': np.where(ok & np.isfinite(mx), mx, np.nan),
           'px_ot2': np.where(ok, np.sum(g(ot), axis=0), np.nan),
           'px_d0713': np.where(ok & (c >= 5), np.sum(g(s07), axis=0) / np.maximum(c, 1), np.nan),
           'px_d1315': np.where(ok & (c >= 5), np.sum(g(s15), axis=0) / np.maximum(c, 1), np.nan)}
    return pd.DataFrame(out)

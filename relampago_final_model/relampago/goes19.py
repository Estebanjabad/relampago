"""GOES-19 GLM -> GOES-16 scale, so the model (trained on GOES-16) sees GOES-19 flashes as GOES-16 would have.

Fitted on 1-6 April 2025, when both satellites observed from 75.2 W (config/goes19_to_goes16.npz, made by
fit_correction.py): 131,641 flashes seen by both, over Argentina, Paraguay, Uruguay and southern Brazil. GOES-19 is the
more sensitive instrument: for the same flash it reports 12% less energy, 25% larger area, 1.2x the groups, 1.4x the
events and 1.3x the pixels, and it detects ~10% more (faint) flashes. Monthly samples Oct 2024 - Nov 2026 show no
calibration change of GOES-19 after April 2025.

Correction, applied to GOES-19 flashes only:
  1. per-flash properties mapped quantile-to-quantile on the same-flash pairs (energy, area, groups, events, pixels,
     total and max event energy);
  2. thinning: each flash kept with the probability that brings the energy distribution of GOES-19 (after step 1) to
     that of GOES-16 (only faint flashes are thinned). Deterministic: the random number comes from the flash id.
The pixel table (which pixels each flash lit) is not changed.
"""
import numpy as np
import pandas as pd

from . import config as C

_T = None
CLEAN_COLS = {'flash_energy': 'energy', 'flash_area_km2': 'area_km2', 'n_groups_flash': 'n_groups'}
L2_COLS = {'n_events': 'n_events', 'n_pix': 'n_pix', 'toe': 'toe', 'max_event_energy': 'max_event'}


def _table():
    global _T
    if _T is None:
        if not C.G19_CORRECTION_FILE.exists():
            raise SystemExit(f'GOES-19 correction file missing: {C.G19_CORRECTION_FILE} (or set RELAMPAGO_G19_CORRECTION=0)')
        _T = dict(np.load(C.G19_CORRECTION_FILE))
    return _T


def is_g19(file_start):
    fs = pd.to_datetime(pd.Series(file_start)).dt.tz_localize(None) if pd.Series(file_start).dt.tz is not None \
        else pd.to_datetime(pd.Series(file_start))
    if C.FORCE_SATELLITE:
        return np.full(len(fs), C.FORCE_SATELLITE == '19')
    return (fs >= pd.Timestamp(C.GOES19_FROM)).to_numpy()


def _map(prop, v):
    t = _table(); v = np.asarray(v, float)
    out = np.exp(np.interp(np.log(np.where(v > 0, v, np.nan)), t[f'q19_{prop}'], t[f'q16_{prop}']))
    return np.where(v > 0, out, v)


def _uniform(file_start, flash_id):
    a = pd.to_datetime(pd.Series(file_start)).astype('int64').to_numpy().astype(np.uint64)
    b = np.asarray(flash_id).astype(np.uint64)
    with np.errstate(over='ignore'):
        h = (b * np.uint64(0x9E3779B97F4A7C15)) ^ (a * np.uint64(0xBF58476D1CE4E5B9))
        h ^= h >> np.uint64(31); h *= np.uint64(0x94D049BB133111EB); h ^= h >> np.uint64(29)
    return (h >> np.uint64(11)).astype(np.float64) / 2.0 ** 53


def active(file_start):
    return C.G19_CORRECTION and bool(len(file_start)) and is_g19(file_start).any()


def correct_flashes(out):
    """Cleaned flash table (glm.clean_flashes columns) -> GOES-19 flashes thinned and mapped to the GOES-16 scale."""
    if not active(out.file_start):
        return out
    t = _table(); g = is_g19(out.file_start)
    e = _map('energy', out.flash_energy.to_numpy())
    pk = t['keep_prob'][np.clip(np.searchsorted(t['energy_edges'], np.log(e)) - 1, 0, len(t['keep_prob']) - 1)]
    keep = ~g | (_uniform(out.file_start, out.flash_id) < pk)
    out = out.copy()
    for col, prop in CLEAN_COLS.items():
        out.loc[g, col] = _map(prop, out.loc[g, col].to_numpy())
    print(f'  GOES-19 correction: {g.sum():,} flashes mapped to the GOES-16 scale, {int((~keep).sum()):,} faint ones thinned',
          flush=True)
    return out[keep].reset_index(drop=True)


def correct_l2(s):
    """Per-flash L2 statistics (glm.load_l2_detail) of GOES-19 flashes -> GOES-16 scale."""
    if not active(s.file_start):
        return s
    g = is_g19(s.file_start); s = s.copy()
    for col, prop in L2_COLS.items():
        s[col] = s[col].astype(float)
        s.loc[g, col] = _map(prop, s.loc[g, col].to_numpy())
    return s

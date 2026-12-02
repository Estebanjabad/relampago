"""Iteration 7: storm-object model with GLM L2 detail (rebuilt 2026-11-23 from the previous session's m4.py + m6.py 'l2').

Per (minute, storm object): LightGBM Tweedie on LMA flashes assigned to the object, averaged over
  - an offset variant (log of k * GLM rate as init_score, the model learns a correction) and
  - a no-offset variant,
plus a small regional 'background' model for LMA flashes far from any GLM object.
Minutes with ABI use the ABI feature set; minutes without ABI fall back to GLM-only models.
Leave-one-storm-group-out CV (relampago_lib.logo_splits) -> out-of-fold per-minute predictions.

python -P models/it7_objects_l2.py <tag>
  -> models/cache/<tag>/{minute_table,objects,lma_obj}.parquet   (reused by later models)
  -> models/preds/it7_<tag>.parquet   columns time, abi_avg, glm_avg, combined, has_abi
Study period / ABI cache are taken from relampago_lib (env RELAMPAGO_STUDY_START / RELAMPAGO_ABI_CACHE override them).
"""
import glob
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_l2 as L  # noqa: E402
import relampago_lib as R  # noqa: E402
import relampago_objects as RO  # noqa: E402

warnings.filterwarnings('ignore')
TAG = sys.argv[1]
CACHE = ROOT / 'models' / 'cache' / TAG
PREDS = ROOT / 'models' / 'preds'
CACHE.mkdir(parents=True, exist_ok=True); PREDS.mkdir(parents=True, exist_ok=True)


def build_tables():
    if (CACHE / 'objects.parquet').exists():
        return (pd.read_parquet(CACHE / 'minute_table.parquet'), pd.read_parquet(CACHE / 'objects.parquet'),
                pd.read_parquet(CACHE / 'lma_obj.parquet'))
    t0 = time.time()
    T = R.build_minute_table().reset_index(drop=True)
    glm, lma, O, M = RO.build_objects(T.time, keep_members=True)
    O = RO.add_object_features(O, T)
    hrs = set(pd.to_datetime(sorted({os.path.basename(p)[:10] for p in glob.glob(str(ROOT / 'glm_l2' / 'hours' / '*_files.parquet'))}),
                             format='%Y%m%d%H', utc=True))
    F = L.object_l2_features(glm, M, covered_hours=hrs)
    O = O.merge(F, on=['time_ns', 'obj'], how='left')
    lma = lma[['time', 'obj', 'obj_dist_km']]
    T.to_parquet(CACHE / 'minute_table.parquet'); O.to_parquet(CACHE / 'objects.parquet'); lma.to_parquet(CACHE / 'lma_obj.parquet')
    print(f'tables built in {time.time() - t0:.0f}s | minutes {len(T)} | object-minutes {len(O)} | '
          f'with L2 detail {O.fed_pix_5m.notna().mean():.4f}', flush=True)
    return T, O, lma


T, O, lma = build_tables()
T['abi_min_tb'] = T.abi_min_tb.clip(lower=-90)
# Truth test (opt-in): count only LMA flashes with area >= RELAMPAGO_TARGET_MIN_AREA km2 (large flashes are counted about
# equally at every range, small ones are not) -> it7_<tag>..._big<A>. Applies to the object target, the background
# target and the per-minute truth T.lma (saved as 'truth' in the predictions).
MIN_AREA = os.environ.get('RELAMPAGO_TARGET_MIN_AREA')
if MIN_AREA:
    _M = 60_000_000_000
    Lc = pd.read_parquet(R.CLEAN / 'lma_clean.parquet')
    Lc = Lc[Lc.distance_km <= R.RADIUS_KM].sort_values('time').reset_index(drop=True)      # same order as RO.build_objects
    assert len(Lc) == len(lma) and (Lc.time.values == lma.time.values).all(), 'LMA order mismatch'
    tmin = lma.time.astype('int64').to_numpy() // _M * _M
    def _counts(sel):
        on = sel & (lma.obj.to_numpy() >= 0)
        tg = pd.Series(1, index=pd.MultiIndex.from_arrays([tmin[on], lma.obj.to_numpy()[on]])).groupby(level=[0, 1]).size()
        o = tg.reindex(pd.MultiIndex.from_arrays([O.time_ns.to_numpy(), O.obj.to_numpy()])).fillna(0).to_numpy()
        t = pd.Series(tmin[sel]).value_counts().reindex(T.time.astype('int64').to_numpy()).fillna(0).to_numpy()
        return o, t
    o_all, t_all = _counts(np.ones(len(lma), bool))
    assert np.allclose(o_all, O.lma.to_numpy()) and np.allclose(t_all, T.lma.to_numpy()), 'recount does not reproduce LMA'
    big = (Lc.area >= float(MIN_AREA)).to_numpy()
    O['lma'], T['lma'] = _counts(big)
    lma = lma[big].reset_index(drop=True)
    print(f'target: LMA flashes >= {MIN_AREA} km2 only ({big.mean():.3f} of flashes)', flush=True)
tns = T.time.astype('int64').to_numpy(); row_of = pd.Series(np.arange(len(T)), index=tns)
O = O[O.time_ns.isin(tns)].reset_index(drop=True); O['trow'] = row_of.reindex(O.time_ns).to_numpy()
bg = (lma[lma.obj == -2].time.astype('int64') // 60_000_000_000 * 60_000_000_000).value_counts()
T['lma_bg'] = bg.reindex(tns).fillna(0).to_numpy()
for c in ['glm_1m', 'glm_2m', 'glm_10m', 'glm_10m_all', 'glm_10m_lag10', 'glm_10m_lag20', 'peak_1m_sofar', 'glm_total_sofar',
          'reg_glm_10m', 'glm_5m_obj', 'fed_max_5m', 'fed_pix_5m', 'fed_pix3_5m', 'fed_max_2m', 'minfa_5m', 'p10fa_5m', 'minfa_2m',
          'events_pf_5m', 'pix_pf_5m', 'toe_pf_5m']:
    O['log_' + c] = np.log1p(O[c])
O['log_energy_pf'] = np.log(O.energy_pf)
L2F = ['log_fed_max_5m', 'log_fed_pix_5m', 'log_fed_pix3_5m', 'log_fed_max_2m', 'log_minfa_5m', 'log_p10fa_5m', 'log_minfa_2m',
       'log_events_pf_5m', 'log_pix_pf_5m', 'log_toe_pf_5m', 'd_fed_max', 'd_minfa', 'd_toe', 'log_toe_5m']
OF_GLM = ['log_glm_1m', 'log_glm_2m', 'log_glm_10m', 'log_glm_10m_all', 'log_glm_10m_lag10', 'log_glm_10m_lag20', 'trend_5v5',
          'trend_10v10', 'age_min', 'log_peak_1m_sofar', 'log_glm_total_sofar', 'geo_area', 'mean_area', 'small_frac', 'groups_pf',
          'log_energy_pf', 'dur_pf', 'spread_km', 'min_dist', 'mean_dist', 'centroid_dist', 'in100_frac', 'n_obj',
          'log_reg_glm_10m', 'share_of_region', 'solar_zenith']
OF_ABI = OF_GLM[:-1] + ['fp_min_tb', 'fp_mean_cell_min_tb', 'fp_cold50', 'fp_cold60', 'fp_cells_le_60', 'fp_d_min_tb', 'fp_d_cold60',
                        'solar_zenith'] + L2F
OF_GLM = OF_GLM + L2F
BF_ABI = ['abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'd_abi_min_tb', 'glm_30m', 'glm_10m', 'solar_zenith', 'abi_age_min']
BF_GLM = ['glm_30m', 'glm_10m', 'solar_zenith']
# Strategy 4 (opt-in): extra ABI channels (C07, C08, C11, C14, C15), env RELAMPAGO_EXTRA_ABI=1 -> it7_<tag>_xabi
XABI = os.environ.get('RELAMPAGO_EXTRA_ABI') == '1'
if XABI:
    sys.path.insert(0, str(ROOT / 'models'))
    import abi_extra_features as XF  # noqa: E402
    t_ = time.time()
    O = O.join(XF.footprint(O)); T = T.join(XF.regional(T))
    FPX = ['fpx_max_wvir', 'fpx_ot2_px', 'fpx_ot2_frac', 'fpx_d0713', 'fpx_d1114', 'fpx_d1315', 'fpx_min_c08', 'fpx_d_max_wvir']
    REGX = ['x_log_ot2_px', 'x_max_wvir', 'x_d0713', 'x_d1315']
    for c in REGX:
        O[c] = T[c].to_numpy()[O.trow]
    OF_ABI = OF_ABI + FPX + REGX
    BF_ABI = BF_ABI + REGX
    print(f'extra ABI features added ({time.time() - t_:.0f}s); footprint coverage {O.fpx_max_wvir.notna().mean():.3f}', flush=True)
# Option A (opt-in): LMA network state (working stations), env RELAMPAGO_NETWORK=1 -> it7_<tag>[_xabi]_net
NET = os.environ.get('RELAMPAGO_NETWORK') == '1'
FULL = {}
if NET:
    sys.path.insert(0, str(ROOT / 'models'))
    import lma_network as NW  # noqa: E402
    T = T.join(NW.per_minute(T))
    for c in NW.COLS:
        O[c] = T[c].to_numpy()[O.trow]
    OF_ABI = OF_ABI + NW.COLS; OF_GLM = OF_GLM + NW.COLS; BF_ABI = BF_ABI + NW.COLS
    BF_GLM = BF_GLM + NW.COLS
    FULL = NW.FULL_NETWORK
    print('network-state features added', flush=True)
# Supplemental radar model (opt-in): RMA1 storm-object features, env RELAMPAGO_RADAR=1 -> it7_<tag>[_xabi][_net]_rad.
# Footprint = ABI footprint around the GLM object; latest full volume that ended <= 12 min before the end of the minute.
# Echo tops are also given relative to the ERA5 0/-10/-40 C levels. NaN where there is no radar (April, gaps): LightGBM
# then uses the other features. The LMA flash altitude is NOT used (it is the truth).
RAD = os.environ.get('RELAMPAGO_RADAR') == '1'
if RAD:
    import relampago_radar as RR  # noqa: E402
    t_ = time.time(); fr = CACHE / 'radar_obj.parquet'
    Rf = pd.read_parquet(fr) if fr.exists() and fr.stat().st_mtime > max(
        p.stat().st_mtime for p in RR.CACHE_DIR.glob('*.npz')) else RR.object_radar_features(O)
    Rf.to_parquet(fr)
    RADF = {'rad_top30': Rf.top30_km, 'rad_top40': Rf.top40_km,
            'rad_top30_m40': Rf.top30_km - Rf.h40_km, 'rad_top40_m10': Rf.top40_km - Rf.h10_km,
            'rad_top30_m0': Rf.top30_km - Rf.h0_km,
            'rad_log_ice': np.log1p(Rf.ice_mass_kg / 1e6), 'rad_log_v35': np.log1p(Rf.vol35_m10_km3),
            'rad_log_v30': np.log1p(Rf.vol30_m10_km3), 'rad_log_zdrcol': np.log1p(Rf.zdrcol_km3),
            'rad_log_kdpcol': np.log1p(Rf.kdpcol_km3), 'rad_d_ice': Rf.d_ice_mass_kg, 'rad_d_v35': Rf.d_vol35_m10_km3,
            'rad_d_top30': Rf.d_top30_km,
            # radar ice per GLM flash: lots of ice but few GLM flashes = GLM-dim candidate
            'rad_ice_per_glm': np.log1p(Rf.ice_mass_kg / 1e6) - np.log1p(O.glm_10m)}
    for c, v in RADF.items():
        O[c] = v.to_numpy()
    OF_ABI = OF_ABI + list(RADF); OF_GLM = OF_GLM + list(RADF)
    print(f'radar features added ({time.time() - t_:.0f}s); object-minutes with radar {O.rad_log_ice.notna().mean():.3f}',
          flush=True)
SUFFIX = ('_xabi' if XABI else '') + ('_net' if NET else '') + ('_rad' if RAD else '') + (f'_big{float(MIN_AREA):g}' if MIN_AREA else '')
GBM = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=300, num_leaves=15,
           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=16, verbosity=-1)
BGP = dict(objective='tweedie', tweedie_variance_power=1.5, learning_rate=0.05, n_estimators=150, num_leaves=7,
           min_child_samples=300, n_jobs=16, verbosity=-1)
EPS = 0.25
LAST_OBJ = {}   # filled by run(): 'rows' = row index into O, 'pred' = out-of-fold object predictions (models/jumps)
SPLITS = None   # optional override of R.logo_splits: function(Tm) -> iterable of (group, train_idx, valid_idx)


def run(mask_T, of, bf, use_offset, seeds=(0, 1, 2)):
    """Train/predict on minutes in mask_T only (LOSO CV); returns per-minute predictions (NaN outside mask), and the
    same predictions with the network-state features set to the full network (FULL; equal to the first when not NET)."""
    Tm = T[mask_T].reset_index(drop=True); rowmap = np.flatnonzero(mask_T)
    inv = np.full(len(T), -1); inv[rowmap] = np.arange(len(rowmap))
    Om = O[mask_T[O.trow]].reset_index(drop=True); Om['mrow'] = inv[Om.trow]; ym = Om.lma.to_numpy(float)
    po = np.zeros(len(Om)); pb = np.zeros(len(Tm)); pof = np.zeros(len(Om)); pbf = np.zeros(len(Tm))
    Of = Om.assign(**FULL); Tf = Tm.assign(**FULL)
    for g, tr, va in (SPLITS or R.logo_splits)(Tm):
        itr = np.zeros(len(Tm), bool); itr[tr] = True; iva = np.zeros(len(Tm), bool); iva[va] = True
        otr, ova = itr[Om.mrow], iva[Om.mrow]
        if ova.any():
            k = ym[otr].sum() / Om.glm_1m[otr].sum(); off = np.log(k * (Om.glm_2m.to_numpy() / 2 + EPS)); p = 0; pf = 0
            for s in seeds:
                m = lgb.LGBMRegressor(**GBM, random_state=s)
                if use_offset:
                    m.fit(Om.loc[otr, of], ym[otr], init_score=off[otr])
                    p = p + np.exp(m.predict(Om.loc[ova, of], raw_score=True) + off[ova])
                    pf = pf + np.exp(m.predict(Of.loc[ova, of], raw_score=True) + off[ova])
                else:
                    m.fit(Om.loc[otr, of], ym[otr]); p = p + m.predict(Om.loc[ova, of]); pf = pf + m.predict(Of.loc[ova, of])
            po[ova] = p / len(seeds); pof[ova] = pf / len(seeds)
        mb = lgb.LGBMRegressor(**BGP, random_state=0).fit(Tm.loc[tr, bf], Tm.lma_bg.iloc[tr])
        pb[va] = mb.predict(Tm.loc[va, bf]); pbf[va] = mb.predict(Tf.loc[va, bf])
    LAST_OBJ.clear(); LAST_OBJ.update(rows=np.flatnonzero(mask_T[O.trow.to_numpy()]), pred=po.copy())
    out = np.full(len(T), np.nan); out[rowmap] = np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + pb
    outf = np.full(len(T), np.nan); outf[rowmap] = np.bincount(Om.mrow, weights=pof, minlength=len(Tm)) + pbf
    return out, outf


if __name__ == '__main__':
    has = T.abi_age_min.notna().to_numpy(); allm = np.ones(len(T), bool)
    t = time.time(); a1, a1f = run(has, OF_ABI, BF_ABI, True); a2, a2f = run(has, OF_ABI, BF_ABI, False)
    abi_avg, abi_full = (a1 + a2) / 2, (a1f + a2f) / 2
    print(f'ABI models {time.time() - t:.0f}s', flush=True)
    t = time.time(); g1, g1f = run(allm, OF_GLM, BF_GLM, True); g2, g2f = run(allm, OF_GLM, BF_GLM, False)
    glm_avg, glm_full = (g1 + g2) / 2, (g1f + g2f) / 2
    print(f'GLM-only models {time.time() - t:.0f}s', flush=True)
    comb = np.where(has, abi_avg, glm_avg); comb_full = np.where(has, abi_full, glm_full)
    out = PREDS / f'it7_{TAG}{SUFFIX}.parquet'
    pd.DataFrame({'time': T.time, 'abi_avg': abi_avg, 'glm_avg': glm_avg, 'combined': comb, 'has_abi': has,
                  'combined_full_network': comb_full, 'truth': T.lma.to_numpy()}).to_parquet(out)
    print('saved', out)

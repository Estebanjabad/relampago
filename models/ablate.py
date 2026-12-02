"""Ablation of 17a (it7 storm-object model + network state + extra ABI channels), tag paper.
Each run changes 17a in the given ways; predictions -> models/preds/abl_<name>.parquet (time, combined, has_abi).

python -P models/ablate.py <name> [--seeds N] [--variant avg|offset|plain] [--drop group,group] [--glm-only]
                                  [--bg-simple]
  --seeds N      number of LightGBM seeds averaged (17a: 3)
  --variant      offset = GLM-rate offset model only, plain = no-offset model only, avg = average of both (17a)
  --drop         feature groups to remove (names in GROUPS below, comma separated)
  --glm-only     use the GLM-only models on every minute (no ABI models at all)
  --drop-feat    individual features to remove (e.g. near-duplicates), comma separated
  --bg-simple    background model (LMA flashes far from every GLM object, 0.8% of flashes) uses only the regional
                 10-min GLM rate
  --obj-extra P  parquet (time_ns, obj, features) merged into the objects, features appended (two-level objects)
'full' with no options must reproduce models/preds/it7_paper_xabi_net.parquet.
"""
import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--variant', default='avg', choices=['avg', 'offset', 'plain'])
ap.add_argument('--drop', default=''); ap.add_argument('--glm-only', action='store_true')
ap.add_argument('--drop-feat', default='', help='individual features to remove, comma separated')
ap.add_argument('--bg-simple', action='store_true')
ap.add_argument('--tag', default='paper')
ap.add_argument('--save-obj', action='store_true', help='also save out-of-fold per-object predictions -> abl_<name>_obj.parquet')
ap.add_argument('--outer', default='', help='FILE:K nested CV for models/jumps: csv (cv_group, fold); fold K is held out, the other groups get inner leave-one-group-out predictions and fold K a prediction from all of them')
ap.add_argument('--obj-extra', default='', help='parquet (time_ns, obj, features) merged into the objects; its features are appended to the object models')
a = ap.parse_args()

os.environ['RELAMPAGO_EXTRA_ABI'] = '1'; os.environ['RELAMPAGO_NETWORK'] = '1'
for k in ('RELAMPAGO_RADAR', 'RELAMPAGO_TARGET_MIN_AREA'):
    os.environ.pop(k, None)
ROOT = Path(__file__).resolve().parent.parent
sys.argv = [sys.argv[0], a.tag]
sys.path.insert(0, str(ROOT / 'models'))
import it7_objects_l2 as M  # noqa: E402  (builds features for tag; defines run())
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FPX = ['fpx_max_wvir', 'fpx_ot2_px', 'fpx_ot2_frac', 'fpx_d0713', 'fpx_d1114', 'fpx_d1315', 'fpx_min_c08', 'fpx_d_max_wvir']
REGX = ['x_log_ot2_px', 'x_max_wvir', 'x_d0713', 'x_d1315']
GROUPS = {
    'glm_rate': ['log_glm_1m', 'log_glm_2m', 'log_glm_10m', 'log_glm_10m_all', 'log_glm_10m_lag10', 'log_glm_10m_lag20',
                 'trend_5v5', 'trend_10v10', 'age_min', 'log_peak_1m_sofar', 'log_glm_total_sofar'],
    'regional': ['log_reg_glm_10m', 'share_of_region', 'n_obj'],
    'size_energy': ['geo_area', 'mean_area', 'small_frac', 'groups_pf', 'log_energy_pf', 'dur_pf'],
    'l2': list(M.L2F),
    'geometry': ['spread_km', 'min_dist', 'mean_dist', 'centroid_dist', 'in100_frac'],
    'abi_c13': ['fp_min_tb', 'fp_mean_cell_min_tb', 'fp_cold50', 'fp_cold60', 'fp_cells_le_60', 'fp_d_min_tb', 'fp_d_cold60',
                'abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'd_abi_min_tb'],
    'extra_abi': FPX + REGX,
    'time_of_day': ['solar_zenith'],
    'network': ['net_nst_1h', 'net_nst_day'],
}
assert set(M.OF_ABI) <= set(sum(GROUPS.values(), [])), set(M.OF_ABI) - set(sum(GROUPS.values(), []))
drop = set(sum((GROUPS[g] for g in a.drop.split(',') if g), [])) | {f for f in a.drop_feat.split(',') if f}
keep = lambda fs: [f for f in fs if f not in drop]
OF_ABI, OF_GLM, BF_ABI, BF_GLM = keep(M.OF_ABI), keep(M.OF_GLM), keep(M.BF_ABI), keep(M.BF_GLM)
if a.bg_simple:
    BF_ABI = BF_GLM = ['glm_10m']
seeds = tuple(range(a.seeds))
if a.outer:
    _f, _k = a.outer.rsplit(':', 1)
    _fold = pd.read_csv(_f, dtype={'cv_group': str}).set_index('cv_group').fold
    _H = 3_600_000_000_000

    def _purge_ok(ns, grp, held):
        """rows not within 60 min of any held-out group's time span"""
        ok = np.ones(len(ns), bool)
        for g in held:
            v = ns[grp == g]
            ok &= (ns < v.min() - _H) | (ns > v.max() + _H)
        return ok

    def outer_splits(Tm):
        ns = Tm.time.astype('int64').to_numpy(); grp = Tm.cv_group.to_numpy()
        f = pd.Series(grp).map(_fold).fillna(-1).to_numpy()
        test = sorted(set(grp[f == int(_k)])); train = sorted(set(grp[f != int(_k)]))
        trrows = np.isin(grp, train) & _purge_ok(ns, grp, test)
        for g in train:
            yield g, np.flatnonzero(trrows & (grp != g) & _purge_ok(ns, grp, [g])), np.flatnonzero(grp == g)
        yield 'outer', np.flatnonzero(trrows), np.flatnonzero(np.isin(grp, test))
    M.SPLITS = outer_splits
if a.obj_extra:
    X = pd.read_parquet(a.obj_extra)
    xf = [c for c in X.columns if c not in ('time_ns', 'obj')]
    n0 = len(M.O); M.O = M.O.merge(X, on=['time_ns', 'obj'], how='left')
    assert len(M.O) == n0
    print(f'extra object features {xf}: coverage {M.O[xf[0]].notna().mean():.4f}', flush=True)
    OF_ABI, OF_GLM = OF_ABI + xf, OF_GLM + xf


OBJ = {}   # model name -> per-object out-of-fold predictions (NaN where the model did not predict)


def _run(mask, of, bf, off):
    r = M.run(mask, of, bf, off, seeds)[0]
    o = np.full(len(M.O), np.nan); o[M.LAST_OBJ['rows']] = M.LAST_OBJ['pred']
    return r, o


def fit(mask, of, bf, key):
    if a.variant in ('offset', 'plain'):
        r, o = _run(mask, of, bf, a.variant == 'offset')
    else:
        (r1, o1), (r2, o2) = _run(mask, of, bf, True), _run(mask, of, bf, False)
        r, o = (r1 + r2) / 2, (o1 + o2) / 2
    OBJ[key] = o
    return r


has = M.T.abi_age_min.notna().to_numpy(); allm = np.ones(len(M.T), bool)
glm = fit(allm, OF_GLM, BF_GLM, 'glm')
comb = glm if a.glm_only else np.where(has, fit(has, OF_ABI, BF_ABI, 'abi'), glm)
if a.save_obj:
    ohas = has[M.O.trow.to_numpy()]
    op = OBJ['glm'] if a.glm_only else np.where(ohas, OBJ['abi'], OBJ['glm'])
    oo = ROOT / 'models' / 'preds' / f'abl_{a.name}_obj.parquet'
    pd.DataFrame({'time_ns': M.O.time_ns, 'obj': M.O.obj, 'pred': op, 'lma': M.O.lma, 'glm_1m': M.O.glm_1m,
                  'cx': M.O.cx, 'cy': M.O.cy, 'has_abi': ohas}).to_parquet(oo)
    print(f'saved {oo}', flush=True)
out = ROOT / 'models' / 'preds' / f'abl_{a.name}.parquet'
pd.DataFrame({'time': M.T.time, 'combined': comb, 'has_abi': has}).to_parquet(out)
print(f'saved {out} | features ABI {len(OF_ABI)} GLM {len(OF_GLM)} | {vars(a)}', flush=True)

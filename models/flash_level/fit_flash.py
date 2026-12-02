"""Strategy 3, step 2: flash-level model, leave-one-storm-group-out.

E[k | GLM flash] with LightGBM (Tweedie) on every GLM flash, summed per minute, plus an orphan model per minute
(LMA flashes no GLM flash is near). Same folds as it7 (R.logo_splits on the minute table).

python -P models/flash_level/fit_flash.py <tag> [variant]
  -> models/preds/flash_<tag>[_<variant>].parquet (time, flash_sum, orphans, pred)
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import relampago_lib as R  # noqa: E402

ID_COLS = ['time', 'm', 'cv_group', 'k', 'in100', 'flash_lat', 'flash_lon']
PARAMS = dict(objective='tweedie', tweedie_variance_power=1.2, learning_rate=0.05, n_estimators=400, num_leaves=31,
              min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              n_jobs=4, verbose=-1)
ORPHAN_FEATS = ['glm', 'glm_10m', 'glm_30m', 'abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'abi_cells_min_le_60',
                'abi_cells_min_le_70', 'd_abi_min_tb', 'abi_min_tb_at_glm', 'glm_mean_area_10m', 'solar_zenith']
PARAM_VARIANTS = {          # variant name -> parameter overrides (features: all)
    'poisson': dict(objective='poisson'),
    'big': dict(num_leaves=63, n_estimators=800, learning_rate=0.03, min_child_samples=1000),
    'small': dict(num_leaves=15, n_estimators=300, min_child_samples=2000),
}
VARIANTS = {
    'all': None,                                         # every feature
    'noxy': ['x', 'y'],                                  # no absolute position (only distance)
    'nomin': 'min_',                                     # no minute-level regional features
}


def fold_fit(Xtr, ytr, Xva, seed, Xva_full=None):
    m = lgb.LGBMRegressor(**{**PARAMS, 'random_state': seed}).fit(Xtr, ytr)
    pf = m.predict(Xva_full) if Xva_full is not None else None
    return m.predict(Xva), m.booster_.feature_importance('gain'), pf


def main(tag, variant='all'):
    t0 = time.time()
    cache = ROOT / 'models' / 'cache' / tag
    T = pd.read_parquet(cache / 'minute_table.parquet').reset_index(drop=True)
    F = pd.read_parquet(cache / 'flashes.parquet'); O = pd.read_parquet(cache / 'orphans.parquet')
    # variant = <base>[_xabi][_net]: xabi = extra ABI channels (strategy 4), net = LMA network state (working stations)
    tok = variant.split('_'); flags = {t for t in tok if t in ('xabi', 'net')}
    variant = '_'.join(t for t in tok if t not in flags) or 'all'
    suffix = ''.join(f'_{f}' for f in ('xabi', 'net') if f in flags)
    sys.path.insert(0, str(ROOT / 'models'))
    orphan_feats = list(ORPHAN_FEATS)
    if 'xabi' in flags:
        import abi_extra_features as XF
        F = pd.concat([F.reset_index(drop=True), XF.at_points(F.time.astype('int64').to_numpy(), F.flash_lat.to_numpy(),
                                                             F.flash_lon.to_numpy())], axis=1)
        reg = XF.regional(T)
        for c in ['x_log_ot2_px', 'x_max_wvir', 'x_d0713', 'x_d1315']:
            F['min_' + c] = reg[c].to_numpy()[F.m.to_numpy()]
    full = {}
    if 'net' in flags:
        import lma_network as NW
        T = T.join(NW.per_minute(T))
        for c in NW.COLS:
            F[c] = T[c].to_numpy()[F.m.to_numpy()]
        orphan_feats += NW.COLS; full = NW.FULL_NETWORK
    feats = [c for c in F.columns if c not in ID_COLS]
    drop = VARIANTS.get(variant)
    PARAMS.update(PARAM_VARIANTS.get(variant, {}))
    if isinstance(drop, list):
        feats = [c for c in feats if c not in drop]
    elif isinstance(drop, str):
        feats = [c for c in feats if not c.startswith(drop)]
    print(f'{len(F)} flashes, {len(feats)} features, variant {variant}')
    X = F[feats].to_numpy(np.float32); y = F.k.to_numpy(float); fm = F.m.to_numpy()
    splits = list(R.logo_splits(T))
    jobs = []
    for g, tr, va in splits:
        in_tr = np.zeros(len(T), bool); in_tr[tr] = True
        in_va = np.zeros(len(T), bool); in_va[va] = True
        b = np.flatnonzero(in_va[fm])
        if len(b):                                       # some storm groups have no GLM flash at all
            jobs.append((np.flatnonzero(in_tr[fm]), b))
    Xf = F[feats].assign(**full).to_numpy(np.float32) if full else None
    res = Parallel(n_jobs=30)(delayed(fold_fit)(X[a], y[a], X[b], 0, None if Xf is None else Xf[b]) for a, b in jobs)
    pk = np.zeros(len(F)); pkf = np.zeros(len(F)); imp = np.zeros(len(feats))
    for (a, b), (p, gi, pf) in zip(jobs, res):
        pk[b] = p; imp += gi; pkf[b] = p if pf is None else pf
    flash_sum = np.bincount(fm, weights=pk, minlength=len(T)); flash_sum_full = np.bincount(fm, weights=pkf, minlength=len(T))
    print(f'flash model done ({time.time() - t0:.0f}s); sum pred k / sum k = {pk.sum() / y.sum():.3f}')
    imp = pd.Series(imp / imp.sum(), index=feats).sort_values(ascending=False)
    print('top features (gain share):', imp.head(15).round(3).to_dict())

    # orphans per minute
    Xo = T[orphan_feats].to_numpy(np.float32); yo = O.orphans.to_numpy(float)
    Xof = T[orphan_feats].assign(**full).to_numpy(np.float32) if full else Xo
    po = np.zeros(len(T)); pof = np.zeros(len(T))
    op = dict(PARAMS, n_estimators=200, min_child_samples=100)
    def ofit(tr, va):
        m = lgb.LGBMRegressor(**op).fit(Xo[tr], yo[tr])
        return m.predict(Xo[va]), m.predict(Xof[va])
    for (g, tr, va), (p, pf) in zip(splits, Parallel(n_jobs=30)(delayed(ofit)(tr, va) for g, tr, va in splits)):
        po[va] = p; pof[va] = pf
    pred = flash_sum + po; pred_full = flash_sum_full + pof
    name = f'flash_{tag}' + ('' if variant == 'all' else f'_{variant}') + suffix
    pd.DataFrame({'time': T.time, 'flash_sum': flash_sum, 'orphans': po, 'pred': pred, 'pred_full_network': pred_full}).to_parquet(ROOT / 'models' / 'preds' / f'{name}.parquet')
    imp.to_csv(ROOT / 'models' / 'preds' / f'{name}_importance.csv')
    print(f'saved {name} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main(*sys.argv[1:])

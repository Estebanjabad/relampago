"""Block-level stacker on it7 (simplified-model candidate, 2026-11-24).

Diagnosis: on 10-min blocks it7 follows LMA changes worse than raw GLM (corr 0.557 vs 0.597; NUEVO 0.651), mostly in
big deep storms. This small second stage predicts each complete 10-min block's LMA total from it7's block total plus
block-level GLM / ABI / network features and the previous blocks (causal: no future blocks). LightGBM Tweedie, LOSO
(relampago_lib.logo_splits on blocks), offset variant (log it7 as init_score) averaged with a no-offset variant.
The block prediction is spread over the block's minutes in proportion to it7's minutes; incomplete blocks keep it7.

python -P models/block_stack.py <tag> <it7 preds file>      e.g.  drop it7_drop_xabi_net.parquet
  -> models/preds/stack_<it7 file stem>.parquet  (time, pred, pred_full_network)
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lma_network as NW  # noqa: E402
import relampago_lib as R  # noqa: E402

warnings.filterwarnings('ignore')
GBM = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=300, num_leaves=7,
           min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, n_jobs=16, verbosity=-1)
SEEDS = (0, 1, 2)
SUMS = ['lma', 'glm', 'groups', 'area_sum', 'small', 'energy', 'dur_sum', 'p', 'pf']
MEANS = ['abi_min_tb', 'abi_cold40_frac', 'abi_cold60_frac', 'abi_mean_tb', 'abi_cells_min_le_60', 'd_abi_min_tb',
         'd_abi_cold60_frac', 'abi_min_tb_at_glm', 'glm_mean_dist', 'solar_zenith'] + NW.COLS


def block_table(T, p, pf):
    d = T.assign(p=p, pf=pf, k=T.time.dt.floor('10min'))
    agg = {c: (c, 'sum') for c in SUMS} | {c: (c, 'mean') for c in MEANS}
    B = d.groupby('k').agg(n=('lma', 'size'), cv_group=('cv_group', 'first'), glm_max1=('glm', 'max'), **agg)
    B = B[B.n == 10].copy(); B.index.name = 'time'
    B['l_glm'] = np.log1p(B.glm); B['l_p'] = np.log1p(B.p); B['l_ratio'] = np.log((B.p + 1) / (B.glm + 1))
    B['gpf'] = B.groups / B.glm.clip(lower=1); B['area_pf'] = B.area_sum / B.glm.clip(lower=1)
    B['small_frac'] = B.small / B.glm.clip(lower=1); B['l_energy_pf'] = np.log1p(B.energy / B.glm.clip(lower=1))
    B['peakiness'] = B.glm_max1 / (B.glm / 10 + 0.1)
    cons = B.index.to_series().diff() == pd.Timedelta(minutes=10)
    for lag in (1, 2):
        ok = cons if lag == 1 else cons & cons.shift(1, fill_value=False)
        for c in ('l_glm', 'l_p'):
            B[f'{c}_lag{lag}'] = B[c].shift(lag).where(ok)
        B[f'd_l_glm_{lag}'] = B.l_glm - B[f'l_glm_lag{lag}']
        B[f'd_l_p_{lag}'] = B.l_p - B[f'l_p_lag{lag}']
    B['d_gpf'] = B.gpf - B.gpf.shift(1).where(cons)
    return B.reset_index()


FEATS = ['l_glm', 'l_p', 'l_ratio', 'gpf', 'area_pf', 'small_frac', 'l_energy_pf', 'peakiness', 'l_glm_lag1', 'l_p_lag1',
         'l_glm_lag2', 'd_l_glm_1', 'd_l_p_1', 'd_l_glm_2', 'd_l_p_2', 'd_gpf'] + MEANS


def fit_oof(B, feats=FEATS):
    y = B.lma.to_numpy(float); off = np.log(B.p.to_numpy() + 0.5); offf = np.log(B.pf.to_numpy() + 0.5)
    X = B[feats]; Xf = B[feats].assign(**NW.FULL_NETWORK)
    Xf['l_p'] = np.log1p(B.pf)   # full-network estimate: it7's own full-network block total
    pred = np.zeros(len(B)); predf = np.zeros(len(B))
    for g, tr, va in R.logo_splits(B):
        a = af = b = bf = 0
        for s in SEEDS:
            m = lgb.LGBMRegressor(**GBM, random_state=s).fit(X.iloc[tr], y[tr], init_score=off[tr])
            a = a + np.exp(m.predict(X.iloc[va], raw_score=True) + off[va])
            af = af + np.exp(m.predict(Xf.iloc[va], raw_score=True) + offf[va])
            m = lgb.LGBMRegressor(**GBM, random_state=s).fit(X.iloc[tr], y[tr])
            b = b + m.predict(X.iloc[va]); bf = bf + m.predict(Xf.iloc[va])
        pred[va] = (a + b) / 2 / len(SEEDS); predf[va] = (af + bf) / 2 / len(SEEDS)
    return pred, predf


def to_minutes(T, p, B, bp):
    k = T.time.dt.floor('10min')
    scale = pd.Series((bp + 1e-3) / (B.p.to_numpy() + 1e-3), index=B.time).reindex(k).to_numpy()
    flat = pd.Series(bp / 10, index=B.time).reindex(k).to_numpy()
    out = np.where(np.isfinite(scale), np.where(p > 1e-3, p * scale, flat), p)
    return out


def main(tag, it7file):
    T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
    T = T.join(NW.per_minute(T))
    a = pd.read_parquet(ROOT / 'models' / 'preds' / it7file); assert (a.time.values == T.time.values).all()
    p, pf = a.combined.to_numpy(), a.combined_full_network.to_numpy()
    B = block_table(T, p, pf)
    bp, bpf = fit_oof(B)
    out = ROOT / 'models' / 'preds' / f'stack_{Path(it7file).stem}.parquet'
    pd.DataFrame({'time': T.time, 'pred': to_minutes(T, p, B, bp), 'pred_full_network': to_minutes(T, pf, B, bpf)}).to_parquet(out)
    print('blocks', len(B), '| saved', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

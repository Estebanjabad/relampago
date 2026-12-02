"""Phase 0 oracle test for strategy 2 (two-component: large LMA flashes ~ what GLM sees + small flashes).
10-min block level, LOSO LightGBM, same features for every variant. Compares target structures, plus oracles."""
import sys; sys.path.insert(0, '/home/ejabad')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
import relampago_lib as R

BIG = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
T = R.build_minute_table().reset_index(drop=True)
l = pd.read_parquet(R.CLEAN / 'lma_clean.parquet'); l = l[l.distance_km <= R.RADIUS_KM]
lb = l[l.area >= BIG].time.dt.floor('1min').value_counts()
T['lma_big'] = lb.reindex(T.time).fillna(0).to_numpy(); T['lma_small'] = T.lma - T.lma_big
T['blk'] = T.time.dt.floor('10min')
agg = T.groupby('blk').agg(n=('lma', 'size'), y=('lma', 'sum'), yb=('lma_big', 'sum'), ys=('lma_small', 'sum'), g=('cv_group', 'first'),
                           glm=('glm', 'sum'), groups=('groups', 'sum'), small=('small', 'sum'), area=('area_sum', 'sum'), energy=('energy', 'sum'))
last = T.groupby('blk').last()
FEAT_LAST = ['glm_30m', 'glm_prev10m', 'glm_trend10', 'glm_geo_area_10m', 'glm_small_frac_10m', 'glm_groups_per_flash_10m',
             'glm_energy_per_flash_10m', 'glm_conc_10m', 'glm_cells_10m_max', 'glm_peak_30m', 'glm_mean_dist', 'abi_min_tb',
             'abi_cold40_frac', 'abi_cold60_frac', 'abi_cells_min_le_60', 'd_abi_min_tb', 'abi_tb_at_glm', 'abi_min_tb_at_glm', 'solar_zenith']
B = agg.join(last[FEAT_LAST]); B = B[B.n == 10].reset_index()
B['lglm'] = np.log1p(B.glm); B['mean_area'] = B.area / B.glm.clip(lower=1)
F = ['lglm'] + FEAT_LAST + ['mean_area']
P = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=400, num_leaves=15, min_child_samples=40,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=8, verbosity=-1)
groups = B.g.to_numpy()

def loso(target):
    p = np.zeros(len(B))
    for g in np.unique(groups):
        va = groups == g; tr = ~va
        p[va] = np.mean([lgb.LGBMRegressor(**P, random_state=s).fit(B.loc[tr, F], target[tr]).predict(B.loc[va, F]) for s in (0, 1)], axis=0)
    return p

y, yb, ys = B.y.to_numpy(float), B.yb.to_numpy(float), B.ys.to_numpy(float)
act = y >= 100
def lr(p): return np.sqrt(np.mean((np.log1p(p[act]) - np.log1p(y[act])) ** 2))
def storm_part(p):
    e = pd.Series(np.log1p(p[act]) - np.log1p(y[act])); s = e.groupby(groups[act]).transform('mean')
    return np.sqrt(np.mean(s ** 2)), np.sqrt(np.mean((e - s) ** 2))
p_tot = loso(y); p_big = loso(yb); p_small = loso(ys)
# storm-level oracle on the small fraction: true storm small/big ratio applied to the predicted big flashes
st = pd.DataFrame({'g': groups, 'yb': yb, 'ys': ys}).groupby('g').sum(); ratio_true = (st.ys / st.yb.clip(lower=1)).reindex(groups).to_numpy()
rows = [('A  direct total', p_tot), ('B  big + small, predicted separately', p_big + p_small),
        ('C  oracle: big predicted, small = big x TRUE storm small/big ratio', p_big * (1 + ratio_true)),
        ('D  oracle: big TRUE, small predicted', yb + p_small), ('E  oracle: big predicted, small TRUE', p_big + ys),
        ('F  oracle: direct total with TRUE storm-level offset removed', None)]
print(f'blocks {len(B)}, active {act.sum()}, storms {len(np.unique(groups[act]))}, big = LMA area >= {BIG} km2 '
      f'({yb.sum() / y.sum():.0%} of flashes)')
for name, p in rows:
    if p is None:
        e = pd.Series(np.log1p(p_tot[act]) - np.log1p(y[act])); e = e - e.groupby(groups[act]).transform('mean')
        print(f'{name:70s} logRMSE {np.sqrt(np.mean(e ** 2)):.3f}'); continue
    s, w = storm_part(p); print(f'{name:70s} logRMSE {lr(p):.3f}   (storm-level {s:.3f}, within-storm {w:.3f})')
# how predictable is each component on its own (log error on its own active blocks)
for name, p, t in [('big flashes alone', p_big, yb), ('small flashes alone', p_small, ys)]:
    m = t >= 50; print(f'{name:22s} logRMSE on blocks with >=50: {np.sqrt(np.mean((np.log1p(p[m]) - np.log1p(t[m])) ** 2)):.3f}')
# storm-level small/big ratio: spread and LOSO predictability from storm-mean GLM features
S = B[act].assign(r=np.log((B.ys + 1) / (B.yb + 1))).groupby('g').agg(r=('r', 'mean'), **{f: (f, 'mean') for f in ['glm_geo_area_10m', 'glm_small_frac_10m', 'glm_groups_per_flash_10m', 'glm_energy_per_flash_10m', 'abi_min_tb', 'lglm']})
print('storm log(small/big): sd', round(float(S.r.std()), 3), '| corr with storm-mean features:', S.corr().r.drop('r').round(2).to_dict())
pd.DataFrame({'blk': B.blk, 'g': groups, 'y': y, 'yb': yb, 'ys': ys, 'p_tot': p_tot, 'p_big': p_big, 'p_small': p_small}).to_parquet(f'/home/ejabad/models/phase0/oracle_blocks_{BIG:g}.parquet')

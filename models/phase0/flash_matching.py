"""Phase 0 feasibility for strategy 3 (flash-level model). Matches each LMA flash (<=100 km) to GLM flashes:
detected = a GLM flash starts within [LMA start - 0.5 s, LMA end + 0.5 s] and lies within 25 km of the LMA centroid
(the usual GLM-vs-LMA detection-efficiency criterion). Reports detection efficiency (DE) by storm and by LMA flash size,
and how block-level LMA/GLM decomposes into DE and 'LMA flashes per detected GLM flash'."""
import sys; sys.path.insert(0, '/home/ejabad')
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import relampago_lib as R

T = R.build_minute_table()
cov = set(T.time.astype('int64'))
l = pd.read_parquet(R.CLEAN / 'lma_clean.parquet'); g = pd.read_parquet(R.CLEAN / 'glm_clean.parquet')
l = l[l.distance_km <= 100].sort_values('time').reset_index(drop=True); g = g[g.distance_km <= 115].sort_values('time').reset_index(drop=True)
l = l[(l.time.dt.floor('1min').astype('int64')).isin(cov)].reset_index(drop=True)
km = R.KM_PER_DEG; c = np.cos(np.radians(R.CENTER_LAT))
lx, ly = ((l.ctr_lon - R.CENTER_LON) * km * c).to_numpy(), ((l.ctr_lat - R.CENTER_LAT) * km).to_numpy()
gx, gy = ((g.flash_lon - R.CENTER_LON) * km * c).to_numpy(), ((g.flash_lat - R.CENTER_LAT) * km).to_numpy()
l_t0 = l.time.astype('int64').to_numpy() / 1e9; l_t1 = l_t0 + l.duration.fillna(0).to_numpy()
g_t = g.time.astype('int64').to_numpy() / 1e9
det = np.zeros(len(l), bool); n_glm_match = np.zeros(len(g), int)
order = np.argsort(g_t)
for i in range(len(l)):
    a, b = np.searchsorted(g_t, l_t0[i] - 0.5), np.searchsorted(g_t, l_t1[i] + 0.5)
    if b > a:
        d = np.hypot(gx[a:b] - lx[i], gy[a:b] - ly[i])
        hit = d <= 25
        if hit.any():
            det[i] = True; n_glm_match[a:b][hit] += 1
l['det'] = det
l['cv_group'] = l.time.dt.floor('1min').map(T.set_index('time').cv_group)
print(f'LMA flashes {len(l)} | overall GLM DE {det.mean():.3f}')
bins = [0, 1, 5, 10, 25, 50, 1e9]
print('DE by LMA flash area (km2):', l.groupby(pd.cut(l.area, bins, right=False)).det.mean().round(3).to_dict())
print('DE by n_points:', l.groupby(pd.cut(l.n_points, [5, 10, 20, 50, 100, 1e9], right=False)).det.mean().round(3).to_dict())
S = l.groupby('cv_group').agg(lma=('det', 'size'), DE=('det', 'mean'),
                              DE_big=('det', lambda x: x[l.loc[x.index, 'area'] >= 5].mean()),
                              DE_small=('det', lambda x: x[l.loc[x.index, 'area'] < 5].mean()),
                              small_frac=('area', lambda a: (a < 5).mean()))
S = S[S.lma >= 2000]
print(S.round(3).to_string())
print('sd across storms of log DE:', round(float(np.log(S.DE).std()), 3), '| of log DE_big:', round(float(np.log(S.DE_big).std()), 3),
      '| of log DE_small:', round(float(np.log(S.DE_small).std()), 3))
# block decomposition: log(LMA/GLM) = -log(DE) + log(GLM-detected LMA / GLM)
l['blk'] = l.time.dt.floor('10min'); g['blk'] = g.time.dt.floor('10min')
Bk = l.groupby('blk').agg(y=('det', 'size'), yd=('det', 'sum'), grp=('cv_group', 'first'))
Bk['glm'] = g[g.distance_km <= 100].groupby('blk').size().reindex(Bk.index).fillna(0)
Bk = Bk[(Bk.y >= 100) & (Bk.glm >= 5)]
lr = np.log(Bk.y / Bk.glm); lde = -np.log(Bk.yd.clip(lower=1) / Bk.y); lm = np.log(Bk.yd.clip(lower=1) / Bk.glm)
print(f'active blocks {len(Bk)}: var log(LMA/GLM) {lr.var():.3f} = var(-log DE) {lde.var():.3f} + var(log matched/GLM) {lm.var():.3f} '
      f'+ 2cov {2 * np.cov(lde, lm)[0, 1]:.3f}')
for name, s in [('-log DE', lde), ('log matched/GLM', lm), ('log LMA/GLM', lr)]:
    st = s.groupby(Bk.grp).transform('mean')
    print(f'{name:16s} storm-level var {st.var():.3f} | within-storm var {(s - st).var():.3f}')
l[['time', 'cv_group', 'area', 'n_points', 'det']].to_parquet('/home/ejabad/models/phase0/lma_detected.parquet')

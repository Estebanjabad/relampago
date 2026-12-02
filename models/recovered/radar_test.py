"""Does radar explain the per-storm GLM->LMA bias?  Object-minutes inside radar coverage; per storm and pooled."""
import sys
sys.path.insert(0, '/home/ejabad')
import numpy as np, pandas as pd
import relampago_radar as RR

S = '/tmp/claude-11239/-home-ejabad/84c06a6d-16e0-4c4f-82e9-bd7469acdef0/scratchpad'
O = pd.read_parquet(f'{S}/objects_filled.parquet')
T = pd.read_parquet(f'{S}/minute_table_filled.parquet')[['time', 'cv_group']]
P = pd.read_parquet('/home/ejabad/storm_viewer/iterations/it8_l2_blend25.parquet').set_index('time').pred
z = RR.load_cache()
st = pd.to_datetime(z['times'], utc=True)
O = O.merge(T, on='time', how='left')
cover = O.time.dt.floor('h').isin(set(st.floor('h')))
O = O[cover].reset_index(drop=True)
F = RR.object_radar_features(O)
O = pd.concat([O, F], axis=1)
O = O[O.ice_mass_kg.notna()]
print(f'object-minutes with radar: {len(O):,}  storms: {sorted(O.cv_group.unique())}')

# per storm: totals in covered hours
reg = T.set_index('time').cv_group
tm = pd.DataFrame({'time': O.time.unique()})
tm['model'] = P.reindex(tm.time).to_numpy()
rows = []
for g, d in O.groupby('cv_group'):
    m = tm[tm.time.isin(d.time)].model.sum()
    rows.append(dict(storm=g, obj_min=len(d), LMA=d.lma.sum(), GLM=d.glm_1m.sum(), LMA_per_GLM=d.lma.sum() / d.glm_1m.sum(),
                     model_over_LMA_region=m / T.merge(pd.DataFrame({'time': d.time.unique()}))
                     .assign(l=lambda x: 0).shape[0] if False else np.nan,
                     ice_t_per_GLM=d.ice_mass_kg.sum() / 1e3 / d.glm_1m.sum(),
                     v35_per_GLM=d.vol35_m10_km3.sum() / d.glm_1m.sum(),
                     v30_per_GLM=d.vol30_m10_km3.sum() / d.glm_1m.sum(),
                     top30_mean=d.top30_km.mean(), zdrcol_per_GLM=d.zdrcol_km3.sum() / d.glm_1m.sum(),
                     ice_t_per_LMA=d.ice_mass_kg.sum() / 1e3 / d.lma.sum()))
R_ = pd.DataFrame(rows).drop(columns='model_over_LMA_region')
pd.set_option('display.width', 220)
print(R_.round(3).to_string(index=False))

# pooled, active object-minutes: does radar-per-GLM explain LMA/GLM?
a = O[(O.glm_1m >= 1) & (O.lma >= 1)].copy()
a['y'] = np.log(a.lma / a.glm_1m)
for c in ['ice_mass_kg', 'vol35_m10_km3', 'vol30_m10_km3', 'zdrcol_km3', 'kdpcol_km3']:
    a['x'] = np.log1p(a[c]) - np.log(a.glm_1m)
    r_all = np.corrcoef(a.x, a.y)[0, 1]
    # within-storm (remove storm means) and between-storm
    dm = a.groupby('cv_group')[['x', 'y']].transform(lambda s: s - s.mean())
    print(f'{c:15s} corr(log radar/GLM, log LMA/GLM): pooled {r_all:+.2f}   within-storm {np.corrcoef(dm.x, dm.y)[0,1]:+.2f}')
for c in ['top30_km', 'top40_km']:
    b = a[a[c].notna()]
    print(f'{c:15s} corr with log LMA/GLM: pooled {np.corrcoef(b[c], b.y)[0,1]:+.2f}')
# raw rate skill: log LMA vs log radar alone, vs log GLM
for c in ['glm_1m', 'ice_mass_kg', 'vol35_m10_km3']:
    print(f'corr(log LMA, log {c}) on object-minutes with LMA>=1: {np.corrcoef(np.log1p(a[c]), np.log(a.lma))[0,1]:.2f}')
O.to_parquet(f'{S}/objects_radar.parquet')

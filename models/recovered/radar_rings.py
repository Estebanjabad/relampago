import numpy as np, pandas as pd
S = '/tmp/claude-11239/-home-ejabad/84c06a6d-16e0-4c4f-82e9-bd7469acdef0/scratchpad'
O = pd.read_parquet(f'{S}/objects_radar.parquet')
O['dist'] = np.hypot(O.cx, O.cy)
O['ring'] = pd.cut(O.dist, [0, 40, 70, 100])
g = O.groupby(['ring', 'cv_group'], observed=True).agg(n=('lma', 'size'), LMA=('lma', 'sum'), GLM=('glm_1m', 'sum'),
                                                       ice=('ice_mass_kg', 'sum'), top40=('top40_km', 'mean'))
g['LMA/GLM'] = g.LMA / g.GLM
g['ice_t/LMA'] = g.ice / 1e3 / g.LMA
pd.set_option('display.width', 200)
print(g.drop(columns='ice').round(2).to_string())
a = O[(O.glm_1m >= 1) & (O.lma >= 1)].copy()
a['y'] = np.log(a.lma / a.glm_1m)
b = a[a.top40_km.notna()]
print('top40 within each storm, corr with log LMA/GLM:', {k: round(np.corrcoef(v.top40_km, v.y)[0, 1], 2) for k, v in b.groupby('cv_group')})
T = pd.read_parquet(f'{S}/minute_table_filled.parquet').set_index('time')
P = pd.read_parquet('/home/ejabad/storm_viewer/iterations/it8_l2_blend25.parquet').set_index('time').pred
O['w'] = O.glm_10m.clip(lower=0.1)
R_ = O.groupby('time').apply(lambda d: pd.Series(dict(
    top40=np.average(d.top40_km.fillna(0), weights=d.w),
    tb=np.average(d.fp_min_tb.fillna(d.fp_min_tb.mean()), weights=d.w) if d.fp_min_tb.notna().any() else np.nan)))
R_['lma'] = T.lma.reindex(R_.index)
R_['pred'] = P.reindex(R_.index)
R_['g'] = T.cv_group.reindex(R_.index)
b = R_.groupby([R_.g, R_.index.floor('10min')]).agg(lma=('lma', 'sum'), pred=('pred', 'sum'), top40=('top40', 'mean'), tb=('tb', 'mean'))
b = b[(b.lma >= 100) & (b.pred > 0)]
b['err'] = np.log(b.lma / b.pred)
s = b.groupby(level=0).agg(LMA_over_model=('err', lambda e: np.exp(e.mean())), top40=('top40', 'mean'), abi_min_tb=('tb', 'mean'), blocks=('err', 'size'))
print(s.round(2))

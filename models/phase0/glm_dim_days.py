"""Which storms are 'GLM-dim' (baseline under-predicts the LMA total) and what sets them apart?
Per storm group (cv_group) on drop minutes: LMA, GLM, LMA/GLM, baseline it7 (net+xabi) pred/LMA, GLM detection efficiency
(flash matching), LMA flash size, distance, local time, LMA network stations, ABI cold tops, radar echo tops.
python -P models/phase0/glm_dim_days.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import numpy as np, pandas as pd  # noqa: E401,E402
import lma_network as NW  # noqa: E402

T = pd.read_parquet(ROOT / 'models/cache/drop/minute_table.parquet').reset_index(drop=True)
T['pred'] = pd.read_parquet(ROOT / 'models/preds/it7_drop_xabi_net.parquet').set_index('time').combined.reindex(T.time).to_numpy()
T = T.join(NW.per_minute(T)[['net_nst_day']])
w = T.lma.clip(lower=0)
T['local_h'] = (T.time.dt.hour + T.time.dt.minute / 60 - 4.3) % 24          # Cordoba ~ UTC-4.3 solar
O = pd.read_parquet(ROOT / 'models/cache/drop/objects.parquet')
Rf = pd.read_parquet(ROOT / 'models/cache/drop/radar_obj.parquet')
O['top30_m40'] = (Rf.top30_km - Rf.h40_km).to_numpy(); O['top30'] = Rf.top30_km.to_numpy()
O['ice_per_glm'] = (np.log1p(Rf.ice_mass_kg / 1e6) - np.log1p(O.glm_10m)).to_numpy()
D = pd.read_parquet(ROOT / 'models/phase0/lma_detected.parquet')

def wavg(df, c, wc):
    m = df[c].notna() & (df[wc] > 0)
    return np.average(df.loc[m, c], weights=df.loc[m, wc]) if m.any() else np.nan

rows = []
for g, d in T.groupby('cv_group'):
    if d.lma.sum() < 1000:
        continue
    o = O[O.time_ns.isin(d.time.astype('int64'))]
    fl = D[D.cv_group == g]
    rows.append(dict(storm=g, first=d.time[d.lma > 0].min().strftime('%m-%d %H'), lma=int(d.lma.sum()),
                     lma_glm=d.lma.sum() / d.glm.sum(), pred_lma=d.pred.sum() / d.lma.sum(),
                     DE=fl.det.mean() if len(fl) else np.nan, DE_big=fl[fl.area >= 5].det.mean() if len(fl) else np.nan,
                     med_area=fl.area.median() if len(fl) else np.nan,
                     dist=wavg(d, 'glm_mean_dist', 'lma'), local_h=wavg(d, 'local_h', 'lma'),
                     stations=wavg(d, 'net_nst_day', 'lma'), abi_min=wavg(d, 'abi_min_tb', 'lma'),
                     top30=wavg(o, 'top30', 'lma'), top30_m40=wavg(o, 'top30_m40', 'lma'),
                     ice_per_glm=wavg(o, 'ice_per_glm', 'lma')))
S = pd.DataFrame(rows).sort_values('pred_lma').set_index('storm')
pd.set_option('display.width', 250)
print(S.round(2).to_string())
S['log_err'] = np.log(S.pred_lma)
print('\nSpearman correlation with log(pred/LMA) over', len(S), 'storms (negative = more under-prediction when higher):')
print(S.drop(columns=['first', 'pred_lma', 'log_err']).corrwith(S.log_err, method='spearman').round(2).sort_values().to_string())
S.to_csv(ROOT / 'models/phase0/glm_dim_days.csv')

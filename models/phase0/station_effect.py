"""Step 3: how much does the LMA network state (number of working stations) shape the LMA 'truth' and it14's error?

Network state per 10-min file from models/cache/lma_stations.parquet (models/lma_stations.py), pooled over +-30 min so
files with few sources still get a stable estimate:
  nst    = highest station count seen on >= 1% of sources (robust number of working stations)
  mean_st = mean number of stations per source within 100 km
Joined to the minute table (models/cache/<tag>), restricted to days with a level-2 archive.

1. check: flashes >= 5 sources within 100 km per 10-min file vs our LMA minute counts
2. per storm: network state vs it14 pred/LMA and LMA/GLM
3. active 10-min blocks: residual of it14 vs network state, between and within storms
4. LOSO residual correction with network-state features: how much logRMSE they buy (storm-level / within-storm)
5. flash recount: flashes with >= 3 sources / >= 5 sources by network state (does a relaxed rule recover weak days?)

python -P models/phase0/station_effect.py <tag>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

tag = sys.argv[1]
pd.set_option('display.width', 220)
S = pd.read_parquet(ROOT / 'models' / 'cache' / 'lma_stations.parquet').sort_values('start').reset_index(drop=True)
S['start'] = pd.to_datetime(S.start, utc=True)
H = S[[f'src_st{k}' for k in range(6, 12)]].to_numpy(float)
H100 = S[[f'src100_st{k}' for k in range(6, 12)]].to_numpy(float)


def pooled(Hm, w=3):
    """Sum the station histograms over +-w files on the same day."""
    out = np.zeros_like(Hm)
    day = S.day.to_numpy()
    for i in range(len(S)):
        lo, hi = max(0, i - w), min(len(S), i + w + 1)
        sel = np.arange(lo, hi)[day[lo:hi] == day[i]]
        out[i] = Hm[sel].sum(0)
    return out


P = pooled(H); P100 = pooled(H100)
tot = P.sum(1, keepdims=True); cum = np.divide(P[:, ::-1].cumsum(1)[:, ::-1], tot, out=np.zeros_like(P), where=tot > 0)
S['nst'] = np.where(tot[:, 0] >= 2000, 6 + (cum >= 0.01).sum(1) - 1, np.nan)
k = np.arange(6, 12)
t100 = P100.sum(1)
S['mean_st'] = np.where(t100 >= 2000, (P100 * k).sum(1) / np.maximum(t100, 1), np.nan)
S['share_8plus'] = np.where(t100 >= 2000, P100[:, 2:].sum(1) / np.maximum(t100, 1), np.nan)

T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
p = pd.read_parquet(ROOT / 'models' / 'preds' / f'it12_{tag}.parquet').pred.to_numpy()
T['p'] = p
fkey = T.time.dt.floor('10min')
Sx = S.set_index('start')
for c in ['nst', 'mean_st', 'share_8plus', 'fl100_np3', 'fl100_np5']:
    T[c] = Sx[c].reindex(fkey).to_numpy()
days_have = set(S.day)
T['have'] = T.time.dt.strftime('%Y%m%d').isin(days_have)
print(f'minutes on days with a level-2 archive: {T.have.mean():.3f}; LMA flashes covered {T.lma[T.have].sum() / T.lma.sum():.3f}')

# 1. check
blk = T[T.have].groupby(fkey[T.have]).agg(lma=('lma', 'sum'), n=('lma', 'size'), np5=('fl100_np5', 'first'))
blk = blk[blk.n == 10]
print(f'1. check: 10-min blocks {len(blk)}; LMA (ours) vs level-2 flashes >= 5 sources within 100 km: '
      f'sum ratio {blk.lma.sum() / blk.np5.sum():.4f}, exact in {(blk.lma == blk.np5).mean():.3f} of blocks')

ok = (T.have & T.abi_age_min.notna()).to_numpy()
D = T[ok].copy()
# 2. per storm
act = D.lma > 0
St = D.groupby('cv_group').agg(lma=('lma', 'sum'), glm=('glm', 'sum'), pred=('p', 'sum'))
St['nst'] = D[act].groupby('cv_group').apply(lambda d: np.average(d.nst.fillna(d.nst.median()), weights=d.lma))
St['mean_st'] = D[act].groupby('cv_group').apply(lambda d: np.average(d.mean_st.fillna(d.mean_st.median()), weights=d.lma))
St = St[St.lma >= 3000]
St['pred/LMA'] = St.pred / St.lma; St['LMA/GLM'] = St.lma / St.glm
print('\n2. per storm (flash-weighted network state):'); print(St.sort_values('mean_st').round(2).to_string())
print(f'   corr(log pred/LMA, mean_st) = {np.corrcoef(np.log(St["pred/LMA"]), St.mean_st)[0, 1]:+.3f}; '
      f'corr(log pred/LMA, nst) = {np.corrcoef(np.log(St["pred/LMA"]), St.nst)[0, 1]:+.3f}  ({len(St)} storms)')

# 3. blocks
D['blk'] = D.time.dt.floor('10min')
B = D.groupby('blk').agg(g=('cv_group', 'first'), y=('lma', 'sum'), glm=('glm', 'sum'), p=('p', 'sum'), n=('lma', 'size'),
                         nst=('nst', 'mean'), mean_st=('mean_st', 'mean'), share_8plus=('share_8plus', 'mean'),
                         np3=('fl100_np3', 'first'), np5=('fl100_np5', 'first'), sz=('solar_zenith', 'mean'),
                         glm_mean_dist=('glm_mean_dist', 'mean'))
B = B[(B.n == 10) & (B.y >= 100)].dropna(subset=['mean_st']).copy()
B['r'] = np.log1p(B.p) - np.log1p(B.y); B['log_p'] = np.log1p(B.p)
sm = B.groupby('g').r.transform('mean')
print(f'\n3. {len(B)} active blocks, {B.g.nunique()} storms; it14 logRMSE here {np.sqrt((B.r ** 2).mean()):.3f}')
for c in ['nst', 'mean_st', 'share_8plus']:
    vs = B[c].groupby(B.g).transform('mean'); Sg = B.groupby('g')[['r', c]].mean()
    print(f'   {c:12s} corr with residual: all {np.corrcoef(B.r, B[c])[0, 1]:+.3f} | between storms {np.corrcoef(Sg.r, Sg[c])[0, 1]:+.3f}'
          f' | within storm {np.corrcoef(B.r - sm, B[c] - vs)[0, 1]:+.3f}')


# 4. LOSO correction
def loso(feats):
    pr = np.zeros(len(B))
    for g in B.g.unique():
        va = (B.g == g).to_numpy()
        m = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, reg_lambda=5, n_jobs=8, verbose=-1).fit(B.loc[~va, feats], B.r[~va])
        pr[va] = m.predict(B.loc[va, feats])
    e = B.r - pr; st = e.groupby(B.g).transform('mean')
    return np.sqrt((e ** 2).mean()), np.sqrt((st ** 2).mean()), np.sqrt(((e - st) ** 2).mean())


print('\n4. LOSO residual correction -> logRMSE total / storm-level / within-storm')
print(f'   none (it14)               {np.sqrt((B.r ** 2).mean()):.3f} / {np.sqrt((sm ** 2).mean()):.3f} / {np.sqrt(((B.r - sm) ** 2).mean()):.3f}')
for name, f in [('control: log_p, sun, dist', ['log_p', 'sz', 'glm_mean_dist']),
                ('+ network state', ['log_p', 'sz', 'glm_mean_dist', 'nst', 'mean_st', 'share_8plus'])]:
    a = loso(f); print(f'   {name:25s} {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f}')

# 5. recount
B['np3/np5'] = B.np3 / B.np5
B['nst_bin'] = pd.cut(B.nst, [5.5, 7.5, 8.5, 9.5, 11.5], labels=['<=7', '8', '9', '10-11'])
print('\n5. flashes with >= 3 sources / with >= 5 sources, by working stations:')
print(B.groupby('nst_bin', observed=True).agg(blocks=('y', 'size'), np3_over_np5=('np3/np5', 'median'),
                                              lma_over_glm=('y', lambda y: np.median(y / B.loc[y.index, 'glm'].clip(lower=1))),
                                              it14_pred_over_lma=('r', lambda r: float(np.exp(np.median(r))))).round(3).to_string())

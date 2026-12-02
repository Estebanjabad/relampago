"""Truth test: 17a trained/scored on ALL LMA flashes vs on LMA flashes >= 5 km2 only (tag paper, minutes with ABI).
How much of the model error is on the truth side (small LMA flashes, counted very differently with range/network)?

python -P models/eval_big_target.py [tag] [area]
Each model is scored against its own truth. Smaller counts carry more Poisson noise, so a Poisson noise floor is shown:
the error a PERFECT model would still get from counting noise alone (truth redrawn as Poisson(truth)).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402
from eval_network import COLS  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else 'paper'
area = sys.argv[2] if len(sys.argv) > 2 else '5'
P = ROOT / 'models' / 'preds'
T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
A = pd.read_parquet(P / f'it7_{tag}_xabi_net.parquet'); B = pd.read_parquet(P / f'it7_{tag}_xabi_net_big{area}.parquet')
assert (A.time.values == T.time.values).all() and (B.time.values == T.time.values).all()
ok = T.abi_age_min.notna().to_numpy()
y_all, y_big = T.lma.to_numpy(float), B.truth.to_numpy(float)
blk = T.time.dt.floor('10min').to_numpy()
# the same 10-min blocks for both truths: complete blocks with >= 100 LMA flashes (all flashes)
D0 = pd.DataFrame({'b': blk[ok], 'g': T.cv_group[ok], 'y': y_all[ok], 'n': 1}).groupby('b').agg(g=('g', 'first'), y=('y', 'sum'), n=('n', 'sum'))
BLOCKS = D0[(D0.n == 10) & (D0.y >= 100)]


def decomp(y, p):
    D = pd.DataFrame({'b': blk[ok], 'y': y[ok], 'p': p[ok]}).groupby('b')[['y', 'p']].sum().loc[BLOCKS.index]
    e = np.log1p(D.p) - np.log1p(D.y); st = e.groupby(BLOCKS.g).transform('mean')
    return np.sqrt((e ** 2).mean()), np.sqrt((st ** 2).mean()), np.sqrt(((e - st) ** 2).mean())


def poisson_floor(y, n=20, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        out.append(decomp(rng.poisson(y).astype(float), y))      # perfect prediction y vs a noisy recount of y
    return np.mean(out, axis=0)


rows = []
for name, y, p in [('all flashes (17a)', y_all, A.combined.to_numpy()), (f'flashes >= {area} km2', y_big, B.combined.to_numpy())]:
    Tk = T[ok].reset_index(drop=True).assign(lma=y[ok])
    r = R.evaluate(Tk, p[ok], name)
    tot, st, wi = decomp(y, p); f_tot, f_st, f_wi = poisson_floor(y)
    r.update({'blocks: total': tot, 'storm level': st, 'within storm': wi,
              'Poisson floor total': f_tot, 'floor storm': f_st, 'floor within': f_wi})
    rows.append(r)
pd.set_option('display.width', 260)
S = pd.DataFrame(rows).set_index('model')
print(S[COLS].round(3).to_string()); print()
print('Same 10-min blocks for both (complete, >= 100 LMA flashes of any size), log error split:')
print(S[['blocks: total', 'storm level', 'within storm', 'Poisson floor total', 'floor storm', 'floor within']].round(3).to_string())

# per storm: storm total pred / truth for both truths
D = pd.DataFrame({'storm': T.cv_group[ok], 'all': y_all[ok], 'big': y_big[ok], 'glm': T.glm[ok],
                  'p_all': A.combined.to_numpy()[ok], 'p_big': B.combined.to_numpy()[ok]}).groupby('storm').sum()
D = D[D['all'] >= 1000]
D['LMA/GLM all'] = D['all'] / D.glm; D['LMA/GLM big'] = D.big / D.glm
D['17a / all'] = D.p_all / D['all']; D['big model / big'] = D.p_big / D.big
print('\nper storm (sorted by 17a):')
print(D.sort_values('17a / all')[['all', 'big', 'LMA/GLM all', 'LMA/GLM big', '17a / all', 'big model / big']].round(2).to_string())
for c in ['17a / all', 'big model / big']:
    l = np.log(D[c])
    print(f'{c:16s}: sd of log storm ratio {l.std():.3f}, median |log| {l.abs().median():.3f}, '
          f'storms off by > x1.25: {(l.abs() > np.log(1.25)).sum()} of {len(l)}')
w = np.log(D[['LMA/GLM all', 'LMA/GLM big']]); print(f'spread of log LMA/GLM across storms: all {w.iloc[:, 0].std():.3f}, big {w.iloc[:, 1].std():.3f}')

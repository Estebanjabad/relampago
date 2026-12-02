"""Per-storm comparison of a new blend (models/preds/it12_<tag>.parquet) with the stored it12, on 10-min active blocks.

python -P models/compare_storms.py <tag>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relampago_lib as R  # noqa: E402

tag = sys.argv[1]
T = pd.read_parquet(ROOT / 'models' / 'cache' / tag / 'minute_table.parquet').reset_index(drop=True)
new = pd.read_parquet(ROOT / 'models' / 'preds' / f'it12_{tag}.parquet').pred.to_numpy()
old = pd.read_parquet(ROOT / 'storm_viewer' / 'iterations' / 'it12_blend10.parquet').set_index('time').pred.reindex(T.time).to_numpy()
ok = T.abi_age_min.notna().to_numpy()
blk = T.time.dt.floor('10min')
D = pd.DataFrame({'blk': blk, 'g': T.cv_group, 'y': T.lma, 'glm': T.glm, 'new': np.where(ok, new, np.nan),
                  'old': np.where(ok, old, np.nan), 'n': 1})
B = D.groupby('blk').agg(g=('g', 'first'), y=('y', 'sum'), glm=('glm', 'sum'), new=('new', 'sum'), old=('old', lambda s: s.sum(min_count=10)),
                         n=('n', 'sum'), nok=('new', 'count'))
B = B[(B.n == 10) & (B.nok == 10) & (B.y >= 100)]
B['e_new'] = np.log1p(B.new) - np.log1p(B.y); B['e_old'] = np.log1p(B.old) - np.log1p(B.y)
S = B.groupby('g').agg(blocks=('y', 'size'), lma=('y', 'sum'), glm=('glm', 'sum'), new_ratio=('new', 'sum'), old_ratio=('old', 'sum'),
                       logRMSE_new=('e_new', lambda e: np.sqrt(np.mean(e ** 2))),
                       logRMSE_old=('e_old', lambda e: np.sqrt(np.nanmean(e ** 2)) if e.notna().any() else np.nan))
S['new_ratio'] /= S.lma; S['old_ratio'] = np.where(S.old_ratio > 0, S.old_ratio / S.lma, np.nan); S['lma/glm'] = S.lma / S.glm
S['old_blocks'] = B.groupby('g').old.count()
# like-for-like: new model on exactly the blocks the old model was scored on
S['logRMSE_new_on_old'] = B[B.old.notna()].groupby('g').e_new.apply(lambda e: np.sqrt(np.mean(e ** 2)))
pd.set_option('display.width', 200)
print('per storm (active 10-min blocks, minutes with ABI). old = stored it12; NaN = storm/blocks not in the old data')
print(S.round(3).sort_values('lma', ascending=False).to_string())
both = B.old.notna()
print(f'\nold blocks: logRMSE new {np.sqrt(np.mean(B.e_new[both] ** 2)):.4f} vs old {np.sqrt(np.mean(B.e_old[both] ** 2)):.4f} ({both.sum()} blocks)')
print(f'all blocks (incl. added days): logRMSE new {np.sqrt(np.mean(B.e_new ** 2)):.4f} ({len(B)} blocks)')
w = S.dropna(subset=['logRMSE_old', 'logRMSE_new_on_old'])
print(f'storms better / worse (old blocks): {(w.logRMSE_new_on_old < w.logRMSE_old - 0.01).sum()} / {(w.logRMSE_new_on_old > w.logRMSE_old + 0.01).sum()} of {len(w)}')

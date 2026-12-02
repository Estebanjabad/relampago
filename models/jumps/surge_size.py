"""Do small / fragment GLM objects distort the surge metrics?  (diagnostic for surge.py v2, main definition r2_m10)

Per eligible object-minute: object size = flashes in its 10-min window (n_win) and spread_km; fragment = another object
within 20 km with more flashes in its window at that minute. Per object segment: peak 10-min LMA mean.
1. where the samples, surges, alerts and wrong alerts are, by object class
2. are fragment surges real?  For each surge episode: does the LMA rate of the whole neighbourhood (all objects within
   25 km at onset) also rise >= 1.5x over the same 10 min, or does the object only gain flashes from its neighbours?
3. scores (out-of-fold, from oof.parquet) restricted to large / independent objects; thresholds as in the run.
Run: python -P models/jumps/surge_size.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.spatial import cKDTree

import detect as D
import surge as SG

MIN = SG.MIN


def main():
    F = pd.read_parquet(D.CACHE / 'surge' / 'r2_m10' / 'oof.parquet').sort_values(['seg', 'time_ns']).reset_index(drop=True)
    G = D.glm_objects()[['cell', 'time_ns', 'n_win', 'spread_km', 'cx', 'cy']]
    F = F.merge(G[['cell', 'time_ns', 'n_win', 'spread_km']], on=['cell', 'time_ns'], how='left')
    O = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'objects.parquet', columns=['obj', 'time_ns', 'lma'])
    Ol = O.set_index(['obj', 'time_ns']).lma
    # fragment flag and neighbourhood members per minute
    frag = np.zeros(len(F), bool); nb = {}
    byt = {t: g for t, g in G.groupby('time_ns')}
    for i, (c, t, x, y, n) in enumerate(zip(F.cell, F.time_ns, F.cx, F.cy, F.n_win)):
        g = byt[t]; d = np.hypot(g.cx.to_numpy() - x, g.cy.to_numpy() - y)
        other = g.cell.to_numpy() != c
        frag[i] = bool(((d <= 20) & other & (g.n_win.to_numpy() > n)).any())
        nb[(c, t)] = g.cell.to_numpy()[d <= 25]
    F['frag'] = frag
    seg_peak = F.groupby('seg').past.transform('max').combine(F.groupby('seg').fut.transform('max'), max)
    F['peak'] = seg_peak
    F['size'] = pd.cut(F.n_win, [0, 20, 50, 150, 1e9], labels=['<20', '20-50', '50-150', '>=150'], right=False)
    H = D.active_hours()
    EV = SG.Events(F, H)
    near = EV.near
    al = F.alert_gbm_1fa.to_numpy()
    ep = EV.EP.merge(F[['seg', 'time_ns', 'frag', 'size', 'n_win']], left_on=['seg', 'start'], right_on=['seg', 'time_ns'])
    print(f'{len(F)} object-minutes, {len(EV.EP)} surge episodes, {al.sum()} alerts at the <= 1 wrong/h point\n')
    print('1. by object size (GLM flashes in the 10-min window) and fragment flag')
    for name, key in (('size', F['size']), ('fragment', F.frag)):
        T = pd.DataFrame({'k': key, 'y': F.y, 'al': al, 'wrong': al & ~near})
        t = T.groupby('k', observed=True).agg(minutes=('y', 'size'), surge_min=('y', 'sum'), alerts=('al', 'sum'), wrong=('wrong', 'sum'))
        t['share_min'] = (t.minutes / t.minutes.sum()).round(2)
        epk = ep['size'] if name == 'size' else ep.frag
        t['episodes'] = epk.value_counts().reindex(t.index).fillna(0).astype(int)
        print(t.to_string(), '\n')
    # 2. neighbourhood test
    rows = []
    for s, st, cell, fr in zip(ep.seg, ep.start, F.set_index('seg').cell.groupby(level=0).first().reindex(ep.seg), ep.frag):
        mem = nb[(cell, st)]
        past = sum(Ol.reindex(pd.MultiIndex.from_arrays([np.full(10, m), st + np.arange(-9, 1) * MIN])).fillna(0).sum() for m in mem) / 10
        fut = sum(Ol.reindex(pd.MultiIndex.from_arrays([np.full(10, m), st + np.arange(1, 11) * MIN])).fillna(0).sum() for m in mem) / 10
        own_p = Ol.reindex(pd.MultiIndex.from_arrays([np.full(10, cell), st + np.arange(-9, 1) * MIN])).fillna(0).mean()
        own_f = Ol.reindex(pd.MultiIndex.from_arrays([np.full(10, cell), st + np.arange(1, 11) * MIN])).fillna(0).mean()
        rows.append(dict(frag=fr, n_members=len(mem), hood_ratio=(fut + 1) / (past + 1), own_gain=own_f - own_p, hood_gain=fut - past))
    R = pd.DataFrame(rows)
    R['real'] = R.hood_ratio >= 1.5
    R['gain_share'] = (R.hood_gain / R.own_gain).clip(-1, 2)
    print('2. does the neighbourhood (all objects within 25 km) also surge?')
    print(R.groupby('frag').agg(episodes=('real', 'size'), hood_rises_1p5=('real', 'mean'), median_hood_ratio=('hood_ratio', 'median'),
                                 median_hood_gain_over_own=('gain_share', 'median')).round(2).to_string(), '\n')
    ep['real'] = R.real.to_numpy()
    # 3. scores restricted
    print('3. scores on subsets (out-of-fold probabilities, same alerts)')
    subsets = {'all': np.ones(len(F), bool), 'n_win >= 20': (F.n_win >= 20).to_numpy(), 'n_win >= 50': (F.n_win >= 50).to_numpy(),
               'not fragment': ~F.frag.to_numpy(), 'n_win >= 20, not fragment': ((F.n_win >= 20) & ~F.frag).to_numpy()}
    for name, m in subsets.items():
        sub = F[m].reset_index(drop=True)
        ev = SG.Events(sub, H)
        w, pod, _ = ev.at(np.flatnonzero(sub.alert_gbm_1fa.to_numpy()))
        aucs = ' '.join(f'{k[2:]}={roc_auc_score(sub.y, sub[k]):.3f}' for k in ('p_gbm_nopred', 'p_glm_trend', 'p_lma_past'))
        print(f'  {name:26s} minutes {len(sub):6d} base {sub.y.mean():.3f} episodes {len(ev.EP):3d} | AUC {aucs} | '
              f'AP gbm {average_precision_score(sub.y, sub.p_gbm_nopred):.3f} | alerts: wrong/h {w:.2f}, warned {pod:.2f}')
    # warned share of real vs redistribution episodes
    _, _, warned = EV.at(np.flatnonzero(al))
    wset = {(s, st) for s, st, _ in warned}
    ep['warned'] = [(s, st) in wset for s, st in zip(ep.seg, ep.start)]
    print('\nwarned share by episode type:')
    print(ep.groupby(['frag', 'real']).warned.agg(['size', 'mean']).round(2).to_string())


if __name__ == '__main__':
    main()

"""Do our storm objects capture storm cells? Statistics of the 6-km GLM objects (10-min window) and the 4-km LMA cells
(5-min window) against what a convective cell is (one updraft core, life cycle ~20-60 min, a few km to ~15 km across),
plus animation data for a few example hours.

  lifetime/size   per track that reached >= 10 LMA flashes/min: minutes alive, equivalent diameter 2*sqrt(2)*rms spread
  composition     per GLM object-minute with >= 10 LMA flashes: how many LMA cells hold >= 15% of them (cores per object)
  fragmentation   per LMA cell-minute with >= 10 flashes: share in its main GLM object, in another object, in none
  merges/splits   per track hour
LMA flashes are assigned to GLM objects exactly as relampago_objects.build_objects does (nearest GLM flash of the
object's 10-min window within 15 km); checked against objects.parquet's per-object LMA counts.
Outputs: models/cache/jumps/cells_check.json, storm_viewer/site/cells_anim.json
Run: python -P models/jumps/cells_check.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, ConvexHull

import relampago_lib as R
import relampago_objects as RO
from track import track
import jumps as J
import detect as D

MIN = J.MIN
CACHE = D.CACHE
ASSIGN_KM = RO.ASSIGN_KM
SITE = ROOT / 'storm_viewer' / 'site'
EP_MIN = 60


def hull(px, py):
    if len(px) >= 3:
        try:
            h = ConvexHull(np.column_stack([px, py]))
            return np.round(np.column_stack([px[h.vertices], py[h.vertices]]), 1).tolist()
        except Exception:
            pass
    return np.round(np.column_stack([px, py]), 1).tolist()


def pick_episodes(LC, TJ):
    """Four 60-min example periods on different days: isolated cell, many cells, most jumps, biggest storm."""
    LC = LC.assign(hour=LC.time.dt.floor('h'), day=(LC.time - pd.Timedelta(hours=12)).dt.date)
    act = LC[LC.r2 >= 10]
    H = pd.DataFrame({'flashes': LC.groupby('hour').n_1m.sum(),
                      'max_cells': act.groupby(['hour', 'time_ns']).cell.nunique().groupby(level=0).max(),
                      'cells': act.groupby('hour').cell.nunique()}).fillna(0)
    H['jumps'] = TJ[TJ.definition == 'schultz2'].time.dt.floor('h').value_counts().reindex(H.index).fillna(0)
    H['day'] = (H.index - pd.Timedelta(hours=12)).date
    picks, used = [], set()
    for name, key, mask in (('Isolated cell', 'flashes', H.max_cells.between(1, 2) & (H.cells <= 3)),
                            ('Many cells at once', 'max_cells', H.flashes > 0),
                            ('Most lightning jumps', 'jumps', H.flashes > 0),
                            ('Largest storm', 'flashes', H.flashes > 0)):
        c = H[mask & ~H.day.isin(used)].sort_values(key, ascending=False)
        if len(c):
            h = c.index[0]; used.add(c.day.iloc[0]); picks.append((name, h))
    return picks


def main():
    glm = pd.read_parquet(R.CLEAN / 'glm_clean.parquet')
    glm = glm[glm.distance_km <= RO.GLM_OBJECT_RADIUS_KM].sort_values('time').reset_index(drop=True)
    gx, gy = (np.asarray(v) for v in RO._xy(glm.flash_lat, glm.flash_lon))
    g0, lma = R.load_flashes()
    lma = lma.sort_values('time').reset_index(drop=True)
    lx, ly = (np.asarray(v) for v in RO._xy(lma.ctr_lat, lma.ctr_lon))
    minutes = R.coverage_minutes(g0)
    lns = lma.time.astype('int64').to_numpy(); gns = glm.time.astype('int64').to_numpy()

    LC = pd.read_parquet(CACHE / 'lma_cells.parquet')
    TJ = pd.read_parquet(CACHE / 'truth_jumps.parquet')
    eps = pick_episodes(LC, TJ)
    ep_min = {}
    for i, (_, h) in enumerate(eps):
        for k in range(EP_MIN):
            ep_min[(h + pd.Timedelta(minutes=k)).value] = i
    hulls = {i: [] for i in range(len(eps))}

    lma_obj = np.full(len(lma), -1, np.int64)
    def on_window(m, fidx, labels):
        la, lb = np.searchsorted(lns, m), np.searchsorted(lns, m + MIN)
        if lb > la:
            d, j = cKDTree(np.column_stack([gx[fidx], gy[fidx]])).query(np.column_stack([lx[la:lb], ly[la:lb]]),
                                                                       distance_upper_bound=ASSIGN_KM)
            hit = np.isfinite(d)
            lma_obj[la:lb][hit] = labels[j[hit]]
            lma_obj[la:lb][~hit] = -2
        e = ep_min.get(m)
        if e is not None:
            for lab in np.unique(labels):
                s = fidx[labels == lab]
                hulls[e].append(dict(t=int((m - eps[e][1].value) // MIN), id=int(lab), n=int(len(s)), h=hull(gx[s], gy[s])))
    _, glm_lab = track(gns, gx, gy, minutes, 10, 6.0, on_window=on_window)
    _, lma_cell = track(lns, lx, ly, minutes, 5, 4.0)

    # check against the model's object table
    O = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'objects.parquet', columns=['obj', 'time_ns', 'lma'])
    m_ns = lns // MIN * MIN
    mine = pd.Series(1, index=pd.MultiIndex.from_arrays([m_ns[lma_obj >= 0], lma_obj[lma_obj >= 0]])).groupby(level=[0, 1]).sum()
    ref = O.set_index(['time_ns', 'obj']).lma
    ref = ref[ref > 0]
    agree = float((mine.reindex(ref.index).fillna(0) == ref).mean())
    print(f'LMA->object assignment reproduces objects.parquet counts in {agree:.4%} of object-minutes')

    out = {'assignment_agreement': agree}
    # lifetime / size / merges per track
    G = D.glm_objects().merge(O, left_on=['cell', 'time_ns'], right_on=['obj', 'time_ns'], how='left', suffixes=('', '_o'))
    G['lma'] = G.lma.fillna(0)
    def tracks(T, rate):
        T = T.assign(diam=2 * np.sqrt(2) * T.spread_km)
        g = T.groupby('cell')
        S = pd.DataFrame({'peak': g[rate].max(), 'life': g.size(), 'merges': g.merged.sum(),
                          'diam': T[T.n_win >= 10].groupby('cell').diam.median()})
        S = S[S.peak >= 10]
        busy = T[T.cell.isin(S.index) & (T.n_win >= 10)]
        return {'tracks': int(len(S)),
                'life_min_q': S.life.quantile([.25, .5, .75]).round(0).tolist(),
                'life_share_20_60': round(float(S.life.between(20, 60).mean()), 3),
                'life_share_gt120': round(float((S.life > 120).mean()), 3),
                'diam_km_q': busy.diam.quantile([.25, .5, .75, .9]).round(1).tolist(),
                'diam_share_gt20': round(float((busy.diam > 20).mean()), 3),
                'merges_per_track_hour': round(float(S.merges.sum() / (S.life.sum() / 60)), 2)}
    out['glm_objects'] = tracks(G, 'lma')
    out['lma_cells'] = tracks(LC, 'n_1m')
    print(out['glm_objects']); print(out['lma_cells'])

    # composition: LMA cells per GLM object-minute, and fragmentation of LMA cells across GLM objects
    F = pd.DataFrame({'m': m_ns, 'cell': lma_cell, 'obj': lma_obj})
    X = F[F.obj >= 0].groupby(['m', 'obj', 'cell']).size().rename('n').reset_index()
    tot = X.groupby(['m', 'obj']).n.transform('sum')
    big = X[tot >= 10]
    share = big.n / tot[tot >= 10]
    cores = big[share >= .15].groupby(['m', 'obj']).size()
    out['cores_per_object'] = {'object_minutes': int(len(cores)),
                               'share_1': round(float((cores == 1).mean()), 3), 'share_2': round(float((cores == 2).mean()), 3),
                               'share_3plus': round(float((cores >= 3).mean()), 3)}
    n_cm = F.groupby(['m', 'cell']).size()
    keep = n_cm[n_cm >= 10].index
    by_obj = F[F.obj >= 0].groupby(['m', 'cell', 'obj']).size()
    main = by_obj.groupby(level=[0, 1]).max().reindex(keep, fill_value=0)
    in_obj = by_obj.groupby(level=[0, 1]).sum().reindex(keep, fill_value=0)
    none = F[F.obj == -2].groupby(['m', 'cell']).size().reindex(keep, fill_value=0)
    n = n_cm.reindex(keep)
    fr = np.column_stack([main / n, (in_obj - main) / n, none / n])
    out['cell_fragmentation'] = {'cell_minutes': int(len(fr)), 'main_object_share': round(float(fr[:, 0].mean()), 3),
                                 'other_object_share': round(float(fr[:, 1].mean()), 3), 'no_object_share': round(float(fr[:, 2].mean()), 3),
                                 'split_share': round(float((fr[:, 1] >= .15).mean()), 3)}
    print(out['cores_per_object']); print(out['cell_fragmentation'])
    (CACHE / 'cells_check.json').write_text(json.dumps(out, indent=1))

    # animation data
    P = pd.read_parquet(D.OBJ_PRED, columns=['time_ns', 'obj', 'pred', 'lma', 'glm_1m'])
    OPA = pd.read_parquet(CACHE / 'op_alerts.parquet')
    OPA = OPA[OPA.definition == 'sustained2']
    anim = []
    for i, (name, h) in enumerate(eps):
        t0, t1 = h.value, h.value + EP_MIN * MIN
        sl = slice(np.searchsorted(lns, t0 - 5 * MIN), np.searchsorted(lns, t1))
        sg = slice(np.searchsorted(gns, t0 - 10 * MIN), np.searchsorted(gns, t1))
        po = P[(P.time_ns >= t0) & (P.time_ns < t1)]
        tj = TJ[(TJ.time_ns >= t0) & (TJ.time_ns < t1) & TJ.definition.isin(['schultz2', 'sustained2', 'obj2'])]
        al = OPA[(OPA.time_ns >= t0) & (OPA.time_ns < t1) & OPA.detector.isin(['glm', 'clf'])]
        lc = LC[(LC.time_ns >= t0) & (LC.time_ns < t1) & (LC.n_win >= 5)]
        anim.append({
            'name': name, 'start': h.tz_convert('America/Argentina/Cordoba').strftime('%Y-%m-%d %H:%M') if h.tzinfo else
                    (h - pd.Timedelta(hours=3)).strftime('%Y-%m-%d %H:%M'),
            # flashes: [minute offset, x, y, id]
            'lma': np.column_stack([(lns[sl] - t0) // MIN, np.round(lx[sl], 1), np.round(ly[sl], 1), lma_cell[sl], lma_obj[sl]]).tolist(),
            'glm': np.column_stack([(gns[sg] - t0) // MIN, np.round(gx[sg], 1), np.round(gy[sg], 1), glm_lab[sg]]).tolist(),
            'obj': hulls[i],
            'objrate': [[int((r.time_ns - t0) // MIN), int(r.obj), round(float(r.lma), 1), round(float(r.pred), 1), round(float(r.glm_1m), 1)]
                        for r in po.itertuples() if r.lma > 0 or r.pred >= 1],
            'cells': [[int((r.time_ns - t0) // MIN), int(r.cell), round(float(r.cx), 1), round(float(r.cy), 1), int(r.n_1m)]
                      for r in lc.itertuples()],
            'jumps': [[int((r.time_ns - t0) // MIN), r.definition, round(float(r.cx), 1), round(float(r.cy), 1)] for r in tj.itertuples()],
            'alerts': [[int((r.time_ns - t0) // MIN), r.detector, round(float(r.cx), 1), round(float(r.cy), 1), bool(r.hit)] for r in al.itertuples()],
        })
        print(f'episode {name}: {anim[-1]["start"]} local, {len(anim[-1]["lma"])} LMA, {len(anim[-1]["glm"])} GLM flashes, '
              f'{len(anim[-1]["jumps"])} jumps')
    (SITE / 'cells_anim.json').write_text(json.dumps({'episodes': anim, 'check': out}, separators=(',', ':')))
    print(f'{SITE / "cells_anim.json"}: {(SITE / "cells_anim.json").stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()

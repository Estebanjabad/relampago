"""Step A2: flash-based storm objects and lightning jumps scored against the radar reference cells (radar_cells.py).

Only times with radar (volume mid-times; flashes within +-4 min of a volume, in the 100-km domain, more than 15 km from
the radar) count.
A. Delimitation, per method of cluster_compare.py (link/peaks/hdbscan/peaktrack) and flash source (LMA cells, GLM objects):
   flashes within +-3 min of a volume are moved to the volume time with the storm motion and given the radar cell under
   them. Among flashes inside radar cells:
     ari           adjusted Rand index between object ids and radar cell ids, per volume, flash-weighted mean
     multi_cell    share of objects (>= 10 such flashes) with >= 2 radar cells holding >= 15% of them (over-merged)
     multi_object  share of radar cells (>= 10 flashes) with >= 2 objects holding >= 15% (over-split)
     id_switch     per radar track seen in consecutive volumes with >= 10 flashes: share of steps where the main object
                   id changes (broken object track)
B. Radar-tracked jump truth (Schultz 2009 style): every LMA flash goes to the radar cell under it at the nearest volume
   (shifted by storm motion over the time difference); per radar track a minute series from its first volume -4 min to
   its last +4 min (zeros inside); merges flag +-4 min around the merged volume. Jump rule as jumps.py: rad2 (2 sigma,
   >= 10/min), rad2s (lasting, as sustained2).
   Scored (best setting over all storms, <= 1 and 2 false alerts per active radar hour, +-2 and +-5 min, 15 km):
   GLM rule and true-LMA rule on each method's GLM objects, model-rate rule and classifier on the 6-km objects, and the
   LMA-cell truth (schultz2 / sustained2) itself as a detector (how well the flash-only truth agrees with radar truth).
Outputs models/cache/jumps/radar/{flash_radar.parquet, compare.json, jump_scores.csv}.
Run: python -P models/jumps/radar_compare.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import relampago_lib as R
import relampago_objects as RO
import jumps as J
import detect as D
import cluster_compare as CC
import grid_jumps as GJ
import radar_cells as RC

MIN = J.MIN
OUT = D.CACHE / 'radar'
CCOUT = D.CACHE / 'cluster_compare'
METHODS = ['link', 'peaks', 'hdbscan', 'peaktrack']
RADAR_XY = RO._xy(-31.44, -64.19)
ACT_LMA = [2.5, 5, 7.5, 10, 15, 20, 25, 35, 50]
CLF_THRS = np.round(np.concatenate([np.arange(0.02, 0.1, 0.01), np.arange(0.1, 0.9, 0.025)]), 3)


def volumes():
    vt, labs = [], []
    for f in sorted(RC.OUTG.glob('*.npz')):
        z = np.load(f)
        vt.append(z['times']); labs.append(z['labels'])
    vt = np.concatenate(vt); labs = np.concatenate(labs)
    o = np.argsort(vt)
    C = pd.read_parquet(OUT / 'cells.parquet')
    return vt[o], labs[o], C


def radar_cell_of(t_ns, x, y, vt, labs, C, motion_t, motion_v, max_dt_min):
    """radar track id under each flash at the nearest volume (shifted by storm motion); -1 = no volume within max_dt,
    0-based ids; -2 = no cell there; -3 = too close to the radar."""
    j = np.clip(np.searchsorted(vt, t_ns), 1, len(vt) - 1)
    j = np.where(np.abs(vt[j - 1] - t_ns) <= np.abs(vt[j] - t_ns), j - 1, j)
    dt = (vt[j] - t_ns) / MIN
    i = np.clip(np.searchsorted(motion_t, t_ns), 0, len(motion_t) - 1)
    xs, ys = x + motion_v[i, 0] * dt, y + motion_v[i, 1] * dt
    ix = ((xs + RC.HALF) // RC.GRID_KM).astype(int); iy = ((ys + RC.HALF) // RC.GRID_KM).astype(int)
    inside = (ix >= 0) & (ix < RC.NG) & (iy >= 0) & (iy < RC.NG)
    seg = np.zeros(len(t_ns), np.int64)
    seg[inside] = labs[j[inside], ix[inside], iy[inside]]
    key = pd.Series(C.cell.to_numpy(), index=pd.MultiIndex.from_arrays([C.time_ns.to_numpy(), C.seg.to_numpy()]))
    out = np.full(len(t_ns), -2, np.int64)
    has = seg > 0
    out[has] = key.reindex(pd.MultiIndex.from_arrays([vt[j[has]], seg[has]])).fillna(-2).astype(np.int64).to_numpy()
    out[np.abs(dt) > max_dt_min] = -1
    out[np.hypot(x - RADAR_XY[0], y - RADAR_XY[1]) <= 15] = -3
    return out, vt[j]


def delimitation(t_ns, rcell, vtime, obj, dt_ok):
    """t_ns, rcell (radar track id), vtime (nearest volume), obj (method object id) per flash."""
    F = pd.DataFrame({'v': vtime, 'r': rcell, 'o': obj})[dt_ok & (rcell >= 0) & (obj >= 0)]
    num = den = 0.0
    for _, g in F.groupby('v'):
        if len(g) >= 20:
            num += adjusted_rand_score(g.r, g.o) * len(g); den += len(g)
    X = F.groupby(['v', 'o', 'r']).size().rename('n').reset_index()
    def multi(a, b):
        tot = X.groupby(['v', a]).n.transform('sum')
        big = X[tot >= 10]
        sh = big.n / tot[tot >= 10]
        k = big[sh >= .15].groupby(['v', a]).size()
        return round(float((k >= 2).mean()), 3), int(len(k))
    mc, n_obj = multi('o', 'r'); mo, n_cell = multi('r', 'o')
    # id switches along radar tracks
    main = X.sort_values('n').groupby(['r', 'v']).tail(1)
    main = main[main.n >= 10].sort_values(['r', 'v'])
    same_r = main.r.to_numpy()[1:] == main.r.to_numpy()[:-1]
    switch = main.o.to_numpy()[1:] != main.o.to_numpy()[:-1]
    return {'ari': round(num / max(den, 1), 3), 'multi_cell': mc, 'objects': n_obj, 'multi_object': mo, 'cells': n_cell,
            'id_switch': round(float(switch[same_r].mean()), 3), 'steps': int(same_r.sum())}


def radar_series(lt, rcell, C, vt):
    """per radar track, per minute LMA counts between first volume -4 and last +4 min; merge flags."""
    m = lt // MIN * MIN
    ok = rcell >= 0
    cnt = pd.DataFrame({'cell': rcell[ok], 'time_ns': m[ok]}).groupby(['cell', 'time_ns']).size()
    g = C.groupby('cell')
    span = pd.DataFrame({'a': g.time_ns.min() // MIN * MIN - 4 * MIN, 'b': g.time_ns.max() // MIN * MIN + 4 * MIN})
    rows = []
    for c, a, b in zip(span.index, span.a, span.b):
        rows.append(pd.DataFrame({'cell': c, 'time_ns': np.arange(a, b + MIN, MIN)}))
    S = pd.concat(rows, ignore_index=True)
    S['n_1m'] = cnt.reindex(pd.MultiIndex.from_arrays([S.cell, S.time_ns])).fillna(0).to_numpy()
    mv = C[C.merged][['cell', 'time_ns']]
    S['merged'] = False
    if len(mv):
        mm = set()
        for c, t in zip(mv.cell, mv.time_ns // MIN * MIN):
            for k in range(-4, 5):
                mm.add((c, t + k * MIN))
        S['merged'] = [(c, t) in mm for c, t in zip(S.cell, S.time_ns)]
    # position: cell centroid of the nearest volume
    pos = C.set_index(['cell', 'time_ns'])[['cx', 'cy']].sort_index()
    S = S.sort_values(['cell', 'time_ns']).reset_index(drop=True)
    P = C[['cell', 'time_ns', 'cx', 'cy']].rename(columns={'time_ns': 'vt'}).sort_values('vt')
    S = pd.merge_asof(S.sort_values('time_ns'), P, left_on='time_ns', right_on='vt', by='cell', direction='nearest')
    return S.sort_values(['cell', 'time_ns']).reset_index(drop=True)


def truth_from(S):
    S = J.series_stats(S, rate_col='n_1m')
    S['merge_recent'] = S.merged
    idx = J.jumps_from_candidates(S, J.candidates(S, **J.DEFS['schultz2']), exclude=S.merge_recent)
    T = S.loc[idx, ['cell', 'time_ns', 'cx', 'cy', 'r2']].reset_index(drop=True)
    L = S.set_index(['cell', 'time_ns']).n_1m
    def mean_rate(c, t0, a, b):
        v = L.reindex(pd.MultiIndex.from_arrays([[c] * (b - a), t0 + np.arange(a, b) * MIN])).to_numpy(float)
        return np.nanmean(v) if np.isfinite(v).any() else np.nan
    before = np.array([mean_rate(c, t, -12, -2) for c, t in zip(T.cell, T.time_ns)])
    after = np.array([mean_rate(c, t, 6, 16) for c, t in zip(T.cell, T.time_ns)])
    return {'rad2': T, 'rad2s': T[after >= 1.5 * before].reset_index(drop=True)}, S


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vt, labs, C = volumes()
    CC.load()
    minutes = CC.DATA['minutes']
    mv = GJ.storm_motion(minutes)
    res = {'radar': {'volumes': int(len(vt)), 'cell_volumes': int(len(C)), 'tracks': int(C.cell.nunique())}}

    # flashes -> radar cells
    lt, lx, ly = CC.DATA['lma']; gt, gx, gy = CC.DATA['glm']
    l_rc, l_vt = radar_cell_of(lt, lx, ly, vt, labs, C, minutes, mv, 4)
    g_rc, g_vt = radar_cell_of(gt, gx, gy, vt, labs, C, minutes, mv, 4)
    l_in = np.hypot(lx, ly) <= R.RADIUS_KM; g_in = np.hypot(gx, gy) <= R.RADIUS_KM
    for name, rc, inn in (('lma', l_rc, l_in), ('glm', g_rc, g_in)):
        cov = inn & (rc != -1) & (rc != -3)
        res['radar'][f'{name}_flashes_with_radar'] = int(cov.sum())
        res['radar'][f'{name}_share_in_cell'] = round(float((rc[cov] >= 0).mean()), 3)
    pd.DataFrame({'time_ns': lt, 'rcell': l_rc}).to_parquet(OUT / 'flash_radar.parquet')
    print(json.dumps(res['radar']), flush=True)

    # A. delimitation (flashes within +-3 min of a volume)
    l_ok = l_in & (np.abs(l_vt - lt) <= 3 * MIN); g_ok = g_in & (np.abs(g_vt - gt) <= 3 * MIN)
    res['delimitation'] = {}
    for m in METHODS:
        for s, t, rc, vtt, ok in (('lma', lt, l_rc, l_vt, l_ok), ('glm', gt, g_rc, g_vt, g_ok)):
            lab = np.load(CCOUT / f'{m}_{s}_labels.npy')
            res['delimitation'][f'{m}_{s}'] = r = delimitation(t, rc, vtt, lab, ok)
            print(m, s, r, flush=True)

    # radar cell stats in the same terms as cluster_compare (tracks reaching >= 10 LMA flashes/min)
    TR, S = truth_from(radar_series(lt, l_rc, C, vt))
    S.to_parquet(OUT / 'radar_series.parquet')
    busy = S.groupby('cell').n_1m.max()
    busy = busy[busy >= 10].index
    Cb = C[C.cell.isin(busy)]
    life = Cb.groupby('cell').time_ns.agg(lambda v: (v.max() - v.min()) / MIN)
    res['radar_cells_busy'] = {'tracks': int(len(busy)), 'diam_median_km': round(float(Cb.diam_km.median()), 1),
                               'diam_share_gt20': round(float((Cb.diam_km > 20).mean()), 3),
                               'life_median_min': float(life.median()), 'life_share_20_60': round(float(life.between(20, 60).mean()), 3),
                               'jumps_rad2': len(TR['rad2']), 'jumps_rad2s': len(TR['rad2s'])}
    print(res['radar_cells_busy'], flush=True)
    for k, T in TR.items():
        T.to_parquet(OUT / f'truth_{k}.parquet')

    # B. jump detection vs radar truth, radar minutes only
    rad_min = np.unique(np.concatenate([vt // MIN * MIN + k * MIN for k in range(-4, 5)]))
    reg = pd.read_parquet(D.CACHE / 'region_lma.parquet')
    H = float(((reg.r2 >= 10) & reg.time_ns.isin(rad_min)).sum() / 60)
    res['radar_active_hours'] = round(H, 1)
    inrad = lambda A: A[A.time_ns.isin(rad_min)]
    TJ = pd.read_parquet(D.CACHE / 'truth_jumps.parquet')
    sets = {}
    for d in ('schultz2', 'sustained2'):
        sets[f'lma_cell_truth_{d}'] = [inrad(TJ[TJ.definition == d])]
    G = D.object_table().merge(pd.read_parquet(D.OBJ_PRED, columns=['time_ns', 'obj', 'lma']), on=['time_ns', 'obj'])
    Sp = D.prepare(G, 'pred')
    sets['model_rate_rule_link'] = [inrad(D.alerts(Sp, k, a)) for k in D.KS for a in D.ACTS['pred']]
    oof = pd.read_parquet(D.CACHE / 'classifier_oof.parquet')
    Sg = D.prepare(G, 'glm_1m').merge(oof[['cell', 'time_ns', 'clf_schultz2', 'clf_sustained2']], on=['cell', 'time_ns'], how='left')
    for col in ('clf_schultz2', 'clf_sustained2'):
        sets[col.replace('clf_', 'classifier_')] = [
            inrad(Sg.loc[J.jumps_from_candidates(Sg, Sg[col].fillna(0) > th, exclude=Sg.merge_recent), ['cell', 'time_ns', 'cx', 'cy']])
            for th in CLF_THRS]
    for m in METHODS:
        CG = pd.read_parquet(CCOUT / f'{m}_glm_cells.parquet')
        SGg, SGl = CC.prep(CG, 'n_1m'), CC.prep(CG, 'lma')
        sets[f'glm_rule_{m}'] = [inrad(D.alerts(SGg, k, a)) for k in D.KS for a in D.ACTS['glm']]
        sets[f'lma_rate_rule_{m}'] = [inrad(D.alerts(SGl, k, a)) for k in D.KS for a in ACT_LMA]
    rows = []
    for name, ss in sets.items():
        for tname, T in TR.items():
            for tol in (2, 5):
                sc = [D.score(A, T, H, tol_min=tol) if len(A) <= 2 * H + len(T) else dict(pod=0.0, fa_per_h=np.inf) for A in ss]
                fr = D.pareto(pd.DataFrame(sc))
                rows.append(dict(detector=name, truth=tname, tol=tol, pod_1fa=round(D.pod_at(fr, 1.0), 3),
                                 pod_2fa=round(D.pod_at(fr, 2.0), 3), n_truth=len(T)))
    JS = pd.DataFrame(rows)
    JS.to_csv(OUT / 'jump_scores.csv', index=False)
    pd.set_option('display.width', 250)
    print(f'\nradar active hours {H:.0f}; truth rad2 {len(TR["rad2"])}, rad2s {len(TR["rad2s"])}')
    for b in ('pod_1fa', 'pod_2fa'):
        print(f'\n{b}'); print(JS.pivot_table(index='detector', columns=['tol', 'truth'], values=b).to_string())
    res['jump_scores'] = JS.to_dict('records')
    (OUT / 'compare.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()

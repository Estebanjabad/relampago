"""Clustering comparison for storm objects: plausibility (B) and usefulness for jumps (C), no radar.

Methods (track2.py), each run on LMA flashes (truth cells; 5-min window, 4-km link) and on GLM flashes (objects; 10-min
window, 6-km link, GLM <= 115 km, LMA flashes assigned to objects as relampago_objects does):
  link       current trackers (single-linkage connected components, ids by shared flashes)
  peaks      link clusters split at peaks of the smoothed flash density (watershed), ids by shared flashes
  hdbscan    HDBSCAN inside each link cluster, ids by shared flashes
  peaktrack  peaks segmentation, ids by matching density peaks (Hungarian, memory 3 min)
B  per track that reached >= 10 LMA flashes/min: life, equivalent diameter, merges per track hour; share of rule
   candidates dropped as merge artefacts; stability = flash-weighted per-minute ARI between the run and a run with nudged
   settings.
C  ceiling: best POD at <= 1 false alert per active hour of the jump rule on each GLM object's TRUE LMA rate (k x act grid,
   all storms, no CV), against the fixed reference truth (current LMA cells: schultz2, sustained2) and against the
   method's own LMA truth; agreement at the nominal rule (2 sigma, >= 10/min) between the method's object jumps and its
   LMA-cell jumps (both directions); raw GLM rule ceiling on the method's objects vs its own truth.
Matching +-2 min, 15 km. Outputs models/cache/jumps/cluster_compare/{<run>_cells.parquet, summary.json}.
Run: python -P models/jumps/cluster_compare.py [method ...]
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score

import relampago_lib as R
import relampago_objects as RO
import jumps as J
import detect as D
import track2 as T2

MIN = J.MIN
OUT = D.CACHE / 'cluster_compare'
ACT_LMA = [2.5, 5, 7.5, 10, 15, 20, 25, 35, 50]
NPROC = int(os.environ.get('NPROC', 96))

SRC = {'lma': dict(window=5, link=4.0, sigma=2.0, sep=6.0, min_n=10, mcs=15, match=6.0),
       'glm': dict(window=10, link=6.0, sigma=3.0, sep=8.0, min_n=5, mcs=8, match=8.0)}


def make(method, s, nudge=False):
    p = dict(SRC[s])
    if method == 'link':
        return T2.Link(p['link'] + (1.0 if nudge else 0.0)), 'votes'
    if method in ('peaks', 'peaktrack'):
        seg = T2.Peaks(p['link'], p['sigma'] + (0.5 if nudge else 0.0), p['sep'] + (2.0 if nudge else 0.0), p['min_n'], 0.1)
        return seg, ('votes' if method == 'peaks' else 'peaks')
    if method == 'hdbscan':
        return T2.Hdb(p['link'], int(p['mcs'] * (1.5 if nudge else 1))), 'votes'
    raise ValueError(method)


# ---- data shared with workers (fork) ----
DATA = {}


def load():
    g0, lma = R.load_flashes()
    minutes = pd.DatetimeIndex(R.coverage_minutes(g0)).asi8
    glm = pd.read_parquet(R.CLEAN / 'glm_clean.parquet')
    glm = glm[glm.distance_km <= RO.GLM_OBJECT_RADIUS_KM].sort_values('time').reset_index(drop=True)
    lma = lma.sort_values('time').reset_index(drop=True)
    gx, gy = (np.asarray(v) for v in RO._xy(glm.flash_lat, glm.flash_lon))
    lx, ly = (np.asarray(v) for v in RO._xy(lma.ctr_lat, lma.ctr_lon))
    DATA.update(minutes=minutes, lma=(lma.time.astype('int64').to_numpy(), lx, ly),
                glm=(glm.time.astype('int64').to_numpy(), gx, gy))


def tasks(s, ntask):
    """Split the covered minutes into independent chunks (runs of consecutive minutes with flashes in the window), packed
    into ~ntask tasks balanced by flash count. Tracker state resets between chunks, so results equal one sequential run."""
    t, _, _ = DATA[s]; m = DATA['minutes']; w = SRC[s]['window']
    n = np.searchsorted(t, m + MIN) - np.searchsorted(t, m + MIN - w * MIN)
    act = m[n > 0]; load_ = n[n > 0]
    cut = np.flatnonzero(np.diff(act) != MIN) + 1
    chunks = list(zip(np.split(act, cut), [x.sum() for x in np.split(load_, cut)]))
    chunks.sort(key=lambda c: -c[1])
    bins = [[] for _ in range(ntask)]; tot = np.zeros(ntask)
    for c, l in chunks:
        i = int(np.argmin(tot)); bins[i].append(c); tot[i] += l
    return [np.sort(np.concatenate(b)) for b in bins if b]


def work(args):
    method, s, nudge, i, mins = args
    seg, mode = make(method, s, nudge)
    t, x, y = DATA[s]
    lma_obj = {}
    on_window = None
    if s == 'glm':
        lt, lx, ly = DATA['lma']
        def on_window(m, idx, labels):
            la, lb = np.searchsorted(lt, m), np.searchsorted(lt, m + MIN)
            if lb > la:
                d, j = cKDTree(np.column_stack([x[idx], y[idx]])).query(np.column_stack([lx[la:lb], ly[la:lb]]),
                                                                       distance_upper_bound=RO.ASSIGN_KM)
                hit = np.isfinite(d)
                lma_obj.update(zip(np.arange(la, lb)[hit], labels[j[hit]]))
    C, lab = T2.track(t, x, y, mins, SRC[s]['window'], seg, mode=mode, match_km=SRC[s]['match'], id0=i * 10_000_000,
                      on_window=on_window)
    k = np.flatnonzero(lab >= 0)
    lo = np.array(list(lma_obj.items()), dtype=np.int64).reshape(-1, 2)
    return C, k, lab[k], lo


def run(method, s, nudge=False, pool=None):
    name = f'{method}_{s}' + ('_nudge' if nudge else '')
    f = OUT / f'{name}_cells.parquet'
    if f.exists() and (OUT / f'{name}_labels.npy').exists():
        return pd.read_parquet(f), np.load(OUT / f'{name}_labels.npy')
    t0 = time.time()
    res = pool.map(work, [(method, s, nudge, i, m) for i, m in enumerate(tasks(s, NPROC * 3))], chunksize=1)
    C = pd.concat([r[0] for r in res if len(r[0])], ignore_index=True)
    lab = np.full(len(DATA[s][0]), -1, np.int64)
    for _, k, l, _ in res:
        lab[k] = l
    if s == 'glm':
        lo = np.vstack([r[3] for r in res])
        lt = DATA['lma'][0]
        cnt = pd.DataFrame({'time_ns': lt[lo[:, 0]] // MIN * MIN, 'cell': lo[:, 1]}).groupby(['time_ns', 'cell']).size()
        C = C.merge(cnt.rename('lma').reset_index(), on=['time_ns', 'cell'], how='left')
        C['lma'] = C.lma.fillna(0)
    C = C.sort_values(['cell', 'time_ns']).reset_index(drop=True)
    C.to_parquet(f); np.save(OUT / f'{name}_labels.npy', lab)
    print(f'  {name}: {len(C)} cell-minutes, {C.cell.nunique()} tracks, {time.time() - t0:.0f} s', flush=True)
    return C, lab


# ---- metrics ----
def prep(C, rate):
    S = J.series_stats(C[['cell', 'time_ns', 'cx', 'cy', 'merged', rate]].copy(), rate_col=rate)
    S['merge_recent'] = S.merged | S.groupby('seg').merged.shift(1, fill_value=False)
    S['cv_group'] = ''
    return S


def truth(S, rate, defn='schultz2'):
    p = J.DEFS['schultz2']
    cand = J.candidates(S, **p)
    idx = J.jumps_from_candidates(S, cand, exclude=S.merge_recent)
    n_all = len(J.jumps_from_candidates(S, cand))
    T = S.loc[idx, ['cell', 'time_ns', 'cx', 'cy']].reset_index(drop=True)
    L = S.set_index(['cell', 'time_ns'])[rate]
    def mean_rate(c, t0, a, b):
        v = L.reindex(pd.MultiIndex.from_arrays([[c] * (b - a), t0 + np.arange(a, b) * MIN])).to_numpy(float)
        return np.nanmean(v) if np.isfinite(v).any() else np.nan
    before = np.array([mean_rate(c, t, -12, -2) for c, t in zip(T.cell, T.time_ns)])
    after = np.array([mean_rate(c, t, 6, 16) for c, t in zip(T.cell, T.time_ns)])
    return {'schultz2': T, 'sustained2': T[after >= 1.5 * before].reset_index(drop=True)}, 1 - len(idx) / max(1, n_all)


def tracks_stats(C, rate):
    C = C.assign(diam=2 * np.sqrt(2) * C.spread_km)
    g = C.groupby('cell')
    S = pd.DataFrame({'peak': g[rate].max(), 'life': g.size(), 'merges': g.merged.sum()})
    S = S[S.peak >= 10]
    busy = C[C.cell.isin(S.index) & (C.n_win >= 10)]
    return {'tracks': int(len(S)), 'life_median_min': float(S.life.median()),
            'life_share_20_60': round(float(S.life.between(20, 60).mean()), 3),
            'diam_median_km': round(float(busy.diam.median()), 1), 'diam_share_gt20': round(float((busy.diam > 20).mean()), 3),
            'merges_per_track_hour': round(float(S.merges.sum() / (S.life.sum() / 60)), 2)}


def stability(lab_a, lab_b, t_ns, min_flashes=20):
    ok = (lab_a >= 0) & (lab_b >= 0)
    m = t_ns[ok] // MIN; a, b = lab_a[ok], lab_b[ok]
    cuts = np.flatnonzero(np.diff(m)) + 1
    num = den = 0.0
    for ia, ib in zip(np.split(a, cuts), np.split(b, cuts)):
        if len(ia) >= min_flashes:
            num += adjusted_rand_score(ia, ib) * len(ia); den += len(ia)
    return round(num / den, 3)


def best_pod(S, T, H, acts, budget=1.0):
    rows = [D.score(D.alerts(S, k, act), T, H) for k in D.KS for act in acts]
    return round(D.pod_at(D.pareto(pd.DataFrame(rows)), budget), 3)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    methods = sys.argv[1:] or ['link', 'peaks', 'hdbscan', 'peaktrack']
    load()
    H = D.active_hours()
    TJ = pd.read_parquet(D.CACHE / 'truth_jumps.parquet')
    fixed = {d: TJ[TJ.definition == d].reset_index(drop=True) for d in ('schultz2', 'sustained2')}
    summ_f = OUT / 'summary.json'
    summary = json.loads(summ_f.read_text()) if summ_f.exists() else {}
    with Pool(NPROC) as pool:
        for method in methods:
            print(f'== {method}', flush=True)
            r = {}
            CL, labL = run(method, 'lma', pool=pool)
            CG, labG = run(method, 'glm', pool=pool)
            for s, lab in (('lma', labL), ('glm', labG)):
                if method != 'peaktrack':
                    _, labN = run(method, s, nudge=True, pool=pool)
                    r[f'stability_{s}'] = stability(lab, labN, DATA[s][0])
            SL = prep(CL, 'n_1m'); SG = prep(CG, 'lma'); SGg = prep(CG, 'n_1m')
            own, art_l = truth(SL, 'n_1m')
            objj, art_g = truth(SG, 'lma')
            r['lma_cells'] = tracks_stats(CL, 'n_1m') | {'merge_artefact_share': round(art_l, 3),
                                                        'jumps_2s': len(own['schultz2']), 'jumps_lasting': len(own['sustained2'])}
            r['glm_objects'] = tracks_stats(CG, 'lma') | {'merge_artefact_share': round(art_g, 3),
                                                         'obj_jumps_2s': len(objj['schultz2'])}
            for d in ('schultz2', 'sustained2'):
                c = {}
                c['ceiling_fixed_truth'] = best_pod(SG, fixed[d], H, ACT_LMA)
                c['ceiling_own_truth'] = best_pod(SG, own[d], H, ACT_LMA)
                c['glm_rule_own_truth'] = best_pod(SGg, own[d], H, D.ACTS['glm'])
                c['glm_rule_fixed_truth'] = best_pod(SGg, fixed[d], H, D.ACTS['glm'])
                A = D.alerts(SG, 2.0, 10.0)
                ma, mt, _ = D.match_alerts(A, own[d])
                c['agree_truth_found'] = round(float(mt.mean()), 3); c['agree_objjumps_matched'] = round(float(ma.mean()), 3)
                r[d] = c
            summary[method] = r
            print(json.dumps(r, indent=1), flush=True)
            summ_f.write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()

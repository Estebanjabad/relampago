"""Why is cell-level jump detection low? A decomposition with all-storm best-grid POD at <= 1 false alert per active hour
(optimistic for every row equally, no CV), 2σ truth (schultz2) and lasting truth (sustained2).

  1. truth self-agreement: the same LMA rule on LMA cells tracked like the GLM objects (10-min window, 6-km link)
  2. perfect estimator: the jump rule on each GLM object's true LMA rate (the estimator's training target)
  3. jump rule on raw GLM and on the model's rate (as in step 1)
  4. GLM response at jumps: per truth jump, nearest GLM object within 15 km: rise of LMA vs GLM (t-1..t+2 vs t-10..t-3)
  5. false alerts of the GLM rule: what the object's true LMA rate does there
Output: why_low.json. Run: python -P models/jumps/why_low.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import relampago_lib as R
from relampago_objects import _xy
from track import track
import jumps as J
import detect as D

CACHE = D.CACHE
ACT_LMA = [2.5, 5, 7.5, 10, 15, 20, 25, 35, 50]


def best_pod(S, T, H, acts, budgets=(1.0, 2.0), **kw):
    rows = []
    for k in D.KS:
        for act in acts:
            rows.append(D.score(D.alerts(S, k, act), T, H, **kw))
    fr = D.pareto(pd.DataFrame(rows))
    return [round(D.pod_at(fr, b), 3) for b in budgets]


def main():
    G = D.object_table()
    P = pd.read_parquet(D.OBJ_PRED, columns=['time_ns', 'obj', 'lma'])
    G = G.merge(P, on=['time_ns', 'obj'], how='left')
    TJ = pd.read_parquet(CACHE / 'truth_jumps.parquet')
    H = D.active_hours()
    out = {}
    S = {'lma_obj': D.prepare(G, 'lma'), 'glm': D.prepare(G, 'glm_1m'), 'pred': D.prepare(G, 'pred')}
    acts = {'lma_obj': ACT_LMA, 'glm': D.ACTS['glm'], 'pred': D.ACTS['pred']}

    # 1. truth self-agreement under GLM-object-like tracking
    glm, lma = R.load_flashes()
    minutes = R.coverage_minutes(glm)
    lx, ly = _xy(lma.ctr_lat, lma.ctr_lon)
    C6, _ = track(lma.time.astype('int64').to_numpy(), np.asarray(lx), np.asarray(ly), minutes, 10, 6.0)
    C6 = J.series_stats(C6)
    C6['merge_recent'] = C6.merged | C6.groupby('seg').merged.shift(1, fill_value=False)
    C6['cv_group'] = ''
    for d in ('schultz2', 'sustained2'):
        T = TJ[TJ.definition == d].reset_index(drop=True)
        A6 = D.alerts(C6, 2.0, 10.0)
        sc = D.score(A6, T, H)
        r = {'self_agreement_lma6km_pm2': [round(sc['pod'], 3), round(sc['fa_per_h'], 2)],
             'self_agreement_lma6km_pm5': round(D.score(A6, T, H, tol_min=5)['pod'], 3)}
        for name in S:
            r[name] = best_pod(S[name], T, H, acts[name])
            r[name + '_pm5'] = best_pod(S[name], T, H, acts[name], tol_min=5)
        out[d] = r
        print(d, r)

    # 4. GLM vs LMA response at truth jumps (nearest object within 15 km at the jump minute)
    T = TJ[TJ.definition == 'schultz2'].reset_index(drop=True)
    L = S['lma_obj'].set_index(['cell', 'time_ns'])
    Gm = G[['cell', 'time_ns', 'cx', 'cy']]
    byt = {t: g for t, g in Gm.groupby('time_ns')}
    resp = []
    for _, j in T.iterrows():
        g = byt.get(j.time_ns)
        if g is None:
            resp.append(None); continue
        dd = np.hypot(g.cx - j.cx, g.cy - j.cy)
        if dd.min() > D.TOL_KM:
            resp.append(None); continue
        c = g.cell.iloc[int(np.argmin(dd.to_numpy()))]
        resp.append(c)
    T['obj'] = resp
    Gi = G.set_index(['cell', 'time_ns'])[['lma', 'glm_1m', 'pred']]
    rows = []
    for _, j in T[T.obj.notna()].iterrows():
        def mean(a, b):
            idx = pd.MultiIndex.from_arrays([[j.obj] * (b - a), j.time_ns + np.arange(a, b) * J.MIN])
            return Gi.reindex(idx).mean()
        pre, post = mean(-10, -2), mean(-1, 3)
        rows.append(dict(lma_pre=pre.lma, lma_post=post.lma, glm_pre=pre.glm_1m, glm_post=post.glm_1m,
                         pred_pre=pre.pred, pred_post=post.pred, cell_r2=j.r2))
    Rr = pd.DataFrame(rows)
    rise = lambda a, b: (Rr[b] >= 1.5 * Rr[a]) & (Rr[b] > 0)
    out['response'] = {
        'jumps_with_object': int(len(Rr)), 'of': int(len(T)),
        'obj_lma_share_of_cell_rate': round(float((Rr.lma_post / Rr.cell_r2).median()), 2),
        'obj_lma_rises_1p5': round(float(rise('lma_pre', 'lma_post').mean()), 3),
        'glm_rises_1p5': round(float(rise('glm_pre', 'glm_post').mean()), 3),
        'pred_rises_1p5': round(float(rise('pred_pre', 'pred_post').mean()), 3),
        'glm_zero_at_jump': round(float((Rr.glm_post == 0).mean()), 3),
        'glm_le1_at_jump': round(float((Rr.glm_post <= 1).mean()), 3),
        'glm_per_lma_at_jump_median': round(float((Rr.glm_post / Rr.lma_post.replace(0, np.nan)).median()), 3),
        'lma_post_median': round(float(Rr.lma_post.median()), 1), 'glm_post_median': round(float(Rr.glm_post.median()), 2),
    }
    print(out['response'])

    # 5. false alerts of the GLM rule (operating points, base run): true LMA rate of that object around the alert
    OP = pd.read_parquet(CACHE / 'op_alerts.parquet')
    fa = OP[(OP.definition == 'schultz2') & (OP.detector == 'glm') & ~OP.hit]
    Ls = S['lma_obj'].set_index(['cell', 'time_ns'])
    rows = []
    for _, a in fa.iterrows():
        def m(a0, b0):
            idx = pd.MultiIndex.from_arrays([[a.cell] * (b0 - a0), a.time_ns + np.arange(a0, b0) * J.MIN])
            return Ls.reindex(idx)
        w = m(-2, 3)
        pre, post = m(-10, -2).lma.mean(), m(-1, 3).lma.mean()
        rows.append(dict(z=float((w.dfrdt / w.sigma).max()), r2=float(w.r2.max()), rise=post >= 1.5 * pre and post > 0, pre=pre, post=post))
    F = pd.DataFrame(rows)
    out['false_alerts'] = {
        'n': int(len(F)),
        'lma_rises_1p5': round(float(F.rise.mean()), 3),
        'lma_z_ge1': round(float((F.z >= 1).mean()), 3), 'lma_z_ge2_but_below_10': round(float(((F.z >= 2) & (F.r2 < 10)).mean()), 3),
        'lma_r2_lt10': round(float((F.r2 < 10).mean()), 3),
        'lma_r2_median': round(float(F.r2.median()), 1),
    }
    print(out['false_alerts'])
    (CACHE / 'why_low.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()

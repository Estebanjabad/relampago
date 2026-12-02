"""Step 1: jump detectors that run the jump rule on a rate series per GLM storm object, and their scores.

Detectors (per 6-km GLM object of the final model, tag paper_link6):
  A  glm   the object's raw GLM flashes per minute (glm_1m, flashes within 100 km)
  B  pred  the final model's out-of-fold predicted LMA flashes per minute for the object
           (models/preds/abl_simple5_link6_obj.parquet, from `ablate.py ... --save-obj`)
Each uses the same rule as the truth (jumps.py) with its own sigma multiplier k and activation threshold act, swept
over a grid, so each detector gets a POD vs false-alert curve. Merge minutes are suppressed as for the truth.

Scoring (match_alerts): an alert matches a truth jump when |alert - jump| <= 2 min and they are <= 15 km apart, one to
one (closest in time first). False alerts are counted per active hour (covered minutes with a regional LMA 2-min rate
>= 10/min).
Run: python -P models/jumps/detect.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import relampago_lib as R
import relampago_objects as RO
import jumps as J
from track import track

CACHE = ROOT / 'models' / 'cache' / 'jumps'
OBJ_PRED = ROOT / 'models' / 'preds' / 'abl_simple5_link6_obj_obj.parquet'
# matching window: an alert matches a jump if it comes at most LEAD min before it or LAG min after it, <= TOL_KM away
LEAD = int(os.environ.get('RELAMPAGO_JUMP_LEAD', 2)); LAG = int(os.environ.get('RELAMPAGO_JUMP_LAG', 2))
TOL_MIN, TOL_KM = LAG, float(os.environ.get('RELAMPAGO_JUMP_KM', 15))
RUN = os.environ.get('RELAMPAGO_JUMP_RUN', '')   # suffix for output files of a variant run (e.g. tol5, lead10)


def out(name):
    p = Path(name)
    return CACHE / (p.stem + (f'_{RUN}' if RUN else '') + p.suffix)
KS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
ACTS = {'glm': [0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 8], 'pred': [2.5, 5, 7.5, 10, 15, 20, 25, 35, 50]}
NOMINAL = {'glm': (2.0, 2.5), 'pred': (2.0, 10.0)}     # 2 sigma; GLM activation = 10/min over the mean LMA/GLM ratio (~3.95)


def glm_objects():
    """GLM objects (same ids as models/cache/paper_link6/objects.parquet) with merge flags and the 100-km GLM rate."""
    f = CACHE / 'glm_objects.parquet'
    if f.exists():
        return pd.read_parquet(f)
    glm = pd.read_parquet(R.CLEAN / 'glm_clean.parquet')
    glm = glm[glm.distance_km <= RO.GLM_OBJECT_RADIUS_KM].sort_values('time').reset_index(drop=True)
    gx, gy = RO._xy(glm.flash_lat, glm.flash_lon)
    g0, _ = R.load_flashes()
    C, _ = track(glm.time.astype('int64').to_numpy(), np.asarray(gx), np.asarray(gy), R.coverage_minutes(g0), 10, 6.0)
    O = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'objects.parquet',
                        columns=['obj', 'time_ns', 'glm_1m', 'cx', 'cy', 'cv_group'])
    C = C.drop(columns=['cx', 'cy']).merge(O, left_on=['time_ns', 'cell'], right_on=['time_ns', 'obj'], how='inner')
    C = C.sort_values(['cell', 'time_ns']).reset_index(drop=True)
    C.to_parquet(f)
    return C


def object_table():
    G = glm_objects()
    P = pd.read_parquet(OBJ_PRED, columns=['time_ns', 'obj', 'pred'])
    G = G.merge(P, on=['time_ns', 'obj'], how='left')
    assert G.pred.notna().all(), 'objects without a prediction'
    return G


def prepare(G, rate_col):
    S = J.series_stats(G[['cell', 'time_ns', 'cx', 'cy', 'merged', 'cv_group', rate_col]].copy(), rate_col=rate_col)
    S['merge_recent'] = S.merged | S.groupby('seg').merged.shift(1, fill_value=False)
    return S


def alerts(S, k, act):
    idx = J.jumps_from_candidates(S, J.candidates(S, k, act), exclude=S.merge_recent)
    return S.loc[idx, ['cell', 'time_ns', 'cx', 'cy', 'cv_group']]


def match_alerts(A, T, tol_min=None, tol_km=TOL_KM, spatial=True, lead=LEAD, lag=LAG):
    """One-to-one matching; returns (alert matched flag, truth matched flag, dt of matches in minutes: alert - jump).
    tol_min (if given) sets a symmetric window and overrides lead/lag."""
    if tol_min is not None:
        lead = lag = tol_min
    at = A.time_ns.to_numpy() // J.MIN; tt = T.time_ns.to_numpy() // J.MIN
    order = np.argsort(tt); tt_s = tt[order]
    pairs = []
    for i, t in enumerate(at):
        lo, hi = np.searchsorted(tt_s, t - lag), np.searchsorted(tt_s, t + lead, side='right')
        for j in order[lo:hi]:
            d = np.hypot(A.cx.iat[i] - T.cx.iat[j], A.cy.iat[i] - T.cy.iat[j]) if spatial else 0.0
            if d <= tol_km:
                pairs.append((abs(t - tt[j]), d, i, j))
    pairs.sort()
    ma, mt = np.zeros(len(A), bool), np.zeros(len(T), bool); dts = []
    for _, _, i, j in pairs:
        if not ma[i] and not mt[j]:
            ma[i] = mt[j] = True; dts.append(int(at[i] - tt[j]))
    return ma, mt, np.array(dts)


def score(A, T, active_hours, **kw):
    ma, mt, dts = match_alerts(A, T, **kw)
    hits, fa = int(mt.sum()), int((~ma).sum())
    return dict(truth=len(T), alerts=len(A), hits=hits, pod=hits / max(1, len(T)), far=fa / max(1, len(A)),
                csi=hits / max(1, len(T) + fa), fa_per_h=fa / active_hours,
                median_dt=float(np.median(dts)) if len(dts) else np.nan)


def active_hours():
    reg = pd.read_parquet(CACHE / 'region_lma.parquet')
    return float((reg.r2 >= 10).sum() / 60)


def pareto(df, x='fa_per_h', y='pod'):
    d = df.sort_values([x, y], ascending=[True, False])
    best, keep = -1, []
    for i, r in d.iterrows():
        if r[y] > best:
            keep.append(i); best = r[y]
    return df.loc[keep].sort_values(x)


def pod_at(front, fa):
    """POD reachable at <= fa false alerts per hour (step function of the Pareto front)."""
    ok = front[front.fa_per_h <= fa]
    return float(ok.pod.max()) if len(ok) else 0.0


def main():
    G = object_table()
    T = pd.read_parquet(CACHE / 'truth_jumps.parquet')
    H = active_hours()
    print(f'active hours {H:.0f}; GLM object-minutes {len(G)}')
    rows = []
    for det in ('glm', 'pred'):
        S = prepare(G, {'glm': 'glm_1m', 'pred': 'pred'}[det])
        for k in KS:
            for act in ACTS[det]:
                A = alerts(S, k, act)
                for d in J.TRUTH_DEFS:
                    rows.append(dict(detector=det, k=k, act=act, definition=d, **score(A, T[T.definition == d], H)))
        k, act = NOMINAL[det]
        A = alerts(S, k, act); A.assign(detector=det).to_parquet(out(f'alerts_nominal_{det}.parquet'))
    grid = pd.DataFrame(rows)
    grid.to_csv(out('step1_grid.csv'), index=False)
    for d in J.TRUTH_DEFS:
        print(f'\n===== truth: {d} ({(T.definition == d).sum()} jumps)')
        for det in ('glm', 'pred'):
            k, act = NOMINAL[det]
            r = grid[(grid.detector == det) & (grid.k == k) & np.isclose(grid.act, act) & (grid.definition == d)]
            if len(r):
                r = r.iloc[0]
                print(f'  {det:5s} nominal k={k} act={r.act:g}: POD {r.pod:.2f}  alerts {r.alerts}  FAR {r.far:.2f}  FA/h {r.fa_per_h:.2f}  CSI {r.csi:.2f}  median dt {r.median_dt:+.0f} min')
        print('  POD at equal false alerts per active hour (best grid setting):')
        for fa in (0.25, 0.5, 1, 2, 4):
            vals = {det: pod_at(pareto(grid[(grid.detector == det) & (grid.definition == d)]), fa) for det in ('glm', 'pred')}
            print(f'    <= {fa:4g} FA/h: GLM {vals["glm"]:.2f}   model {vals["pred"]:.2f}')


if __name__ == '__main__':
    main()

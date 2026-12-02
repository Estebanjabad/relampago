"""Object-free lightning jumps: the jump rule on every point of a storm-following grid (no clustering, no tracks).

Grid: flashes are shifted into a frame that moves with the storms (x' = x - X(t), X = cumulative storm motion), binned
per minute on a 1-km grid; each grid point's rate n(t) = flashes of that minute within RADIUS km (disk sum). In the moving
frame a storm stays put, so a grid point's series is the history of the same piece of storm.
Storm motion (causal, one vector for the domain): flash-weighted median over GLM object tracks (link objects with >= 5
window flashes) of their 10-min centroid displacement, over the last 20 min; < 3 samples -> previous minute's value
(same run of covered minutes), else 0; |v| <= 1.5 km/min.
Rule per grid point (jumps.py definitions): R2(t) = (n(t)+n(t-1))/2, DFRDT = (R2(t)-R2(t-2))/2, sigma = std of DFRDT at
t-2..t-10, candidate = R2 >= act and DFRDT > k sigma (sigma 0 counts as infinitely many sigmas) and mean n over t-12..t-3
>= h (the spot was already active, like the 13-min cell history). Candidate points of one minute that touch form one
region, located at its largest DFRDT; a region with another candidate region within 10 km (moving frame) in the previous
6 min continues that jump; otherwise it is a new jump (alert).
Variants: glm_r5 (GLM, 5-km disk rate), glm_r5_max8 (each point takes the largest 5-km disk rate within +-8 km, so a
core drifting inside its storm does not look like a jump), lma_r5 / lma_r5_max8 (LMA: the object-free "perfect
information" ceiling; lma_r5_max8 gives the object-free truth grid2 = k 2, act 10, h 1; grid2s = lasting: mean n over
t+6..t+15 >= 1.5x the mean over t-12..t-3). v1 (no max filter, 10-km dedup, low act grid; models/recovered/grid_jumps_v1.py)
gave >= 3.5 GLM alerts per active hour at every setting: drifting cores trigger fixed grid points.
Scoring (detect.py): best POD over the k x act x h grid at <= 1 (and 2) false alerts per active hour, all storms (no CV;
optimistic equally for every row, as why_low.py), +-2 and +-5 min, 15 km. Baselines on the same protocol: the GLM rule
and the true LMA rate on the 6-km GLM objects.
Outputs models/cache/jumps/grid/{alerts_<variant>.parquet, summary.csv, summary.json}.
Run: python -P models/jumps/grid_jumps.py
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
from scipy import ndimage
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

import relampago_lib as R
import relampago_objects as RO
import jumps as J
import detect as D

MIN = J.MIN
OUT = D.CACHE / 'grid'
NPROC = int(os.environ.get('NPROC', 96))
BLOCK, WARM, TAIL = 120, 20, 16
DEDUP_KM, MERGE_MIN = 15.0, 6
KS = [1.5, 2.0, 2.5, 3.0, 4.0]
ACTS = {'glm': [1, 2, 3, 4, 6, 8, 10, 12, 15, 20], 'lma': [5, 10, 15, 20, 25, 35, 50, 75, 100]}
HS = {'glm': [0.0, 0.25, 1.0], 'lma': [0.0, 1.0, 3.0]}
# (source, disk radius km, moving grid, neighbourhood-maximum half-width km (0 = off))
VARIANTS = {'glm_r5': ('glm', 5, True, 0), 'glm_r5_max8': ('glm', 5, True, 8),
            'lma_r5': ('lma', 5, True, 0), 'lma_r5_max8': ('lma', 5, True, 8)}
TRUTH_VARIANT = 'lma_r5_max8'
TRUTH_COMBO = (2.0, 10.0, 1.0)
DATA = {}


def storm_motion(minutes):
    G = D.glm_objects()[['cell', 'time_ns', 'cx', 'cy', 'n_win']]
    P = G.assign(time_ns=G.time_ns + 10 * MIN)[['cell', 'time_ns', 'cx', 'cy']]
    V = G.merge(P, on=['cell', 'time_ns'], suffixes=('', '_p'))
    V = V[V.n_win >= 5]
    V = V.assign(vx=(V.cx - V.cx_p) / 10, vy=(V.cy - V.cy_p) / 10).sort_values('time_ns')
    t, vx, vy, w = V.time_ns.to_numpy(), V.vx.to_numpy(), V.vy.to_numpy(), V.n_win.to_numpy(float)
    def wmed(v, w):
        o = np.argsort(v); c = np.cumsum(w[o]); return v[o][np.searchsorted(c, c[-1] / 2)]
    out = np.zeros((len(minutes), 2)); prev_m = None
    for i, m in enumerate(minutes):
        a, b = np.searchsorted(t, m - 20 * MIN), np.searchsorted(t, m, side='right')
        if b - a >= 3:
            out[i] = wmed(vx[a:b], w[a:b]), wmed(vy[a:b], w[a:b])
        elif prev_m is not None and m - prev_m == MIN:
            out[i] = out[i - 1]
        prev_m = m
    sp = np.hypot(out[:, 0], out[:, 1])
    out *= np.minimum(1, 1.5 / np.maximum(sp, 1e-9))[:, None]
    return out


def pieces(minutes):
    """(minute index range with warm-up/tail, first scored index, end scored index) over runs of covered minutes."""
    cut = np.flatnonzero(np.diff(minutes) != MIN) + 1
    starts = np.r_[0, cut]; ends = np.r_[cut, len(minutes)]
    out = []
    for s0, e0 in zip(starts, ends):
        for s in range(s0, e0, BLOCK):
            e = min(s + BLOCK, e0)
            out.append((max(s0, s - WARM), min(e0, e + TAIL), s, e))
    return out


def disk(r):
    a = np.arange(-int(r), int(r) + 1)
    return (a[:, None] ** 2 + a[None, :] ** 2 <= r * r).astype(np.float32)


def work(args):
    variant, (i0, i1, s, e) = args
    src, radius, moving, maxkm = VARIANTS[variant]
    t_ns, x, y = DATA[src]
    mins = DATA['minutes'][i0:i1]
    a, b = np.searchsorted(t_ns, mins[0]), np.searchsorted(t_ns, mins[-1] + MIN)
    # any flash in the scored part (incl. 13 min of history)?
    if np.searchsorted(t_ns, DATA['minutes'][e - 1] + MIN) == np.searchsorted(t_ns, DATA['minutes'][max(i0, s - 13)]):
        return {}
    v = DATA['motion'][i0:i1] if moving else np.zeros((i1 - i0, 2))
    X = np.vstack([[0, 0], np.cumsum(v[:-1], axis=0)])
    fm = np.searchsorted(mins, t_ns[a:b] // MIN * MIN)
    ok = (fm < len(mins)) & (mins[np.minimum(fm, len(mins) - 1)] == t_ns[a:b] // MIN * MIN)
    fm = fm[ok]; xs = x[a:b][ok] - X[fm, 0]; ys = y[a:b][ok] - X[fm, 1]
    T = len(mins)
    if len(fm) == 0 or T < 20:
        return {}
    pad = radius + 2
    x0, y0 = xs.min() - pad, ys.min() - pad
    nx, ny = int(xs.max() - x0 + pad) + 1, int(ys.max() - y0 + pad) + 1
    ix, iy = (xs - x0).astype(int), (ys - y0).astype(int)
    cnt = np.bincount((fm * nx + ix) * ny + iy, minlength=T * nx * ny).reshape(T, nx, ny).astype(np.float32)
    n = np.rint(fftconvolve(cnt, disk(radius)[None], mode='same', axes=(1, 2))).astype(np.float32)
    del cnt
    if maxkm:
        n = ndimage.maximum_filter(n, size=(1, 2 * maxkm + 1, 2 * maxkm + 1), mode='constant')
    r2 = np.full_like(n, np.nan); r2[1:] = (n[1:] + n[:-1]) / 2
    dfr = np.full_like(n, np.nan); dfr[2:] = (r2[2:] - r2[:-2]) / 2
    lags = np.stack([np.roll(dfr, k, axis=0) for k in (2, 4, 6, 8, 10)])
    sig = lags.std(axis=0, ddof=1); sig[:12] = np.nan
    del lags
    cs = np.concatenate([np.zeros((1, nx, ny), np.float32), np.cumsum(n, axis=0, dtype=np.float32)])
    hmean = np.full_like(n, np.nan); hmean[12:] = (cs[10:T - 2] - cs[0:T - 12]) / 10          # n over t-12..t-3
    after = np.full_like(n, np.nan); after[:T - 15] = (cs[16:] - cs[6:T - 9]) / 10            # n over t+6..t+15
    del cs
    with np.errstate(invalid='ignore', divide='ignore'):
        z = np.where(sig > 0, dfr / sig, np.where(dfr > 0, np.inf, 0)).astype(np.float32)
    valid = np.zeros(T, bool); valid[13:] = True
    scored = np.zeros(T, bool); scored[s - i0:e - i0] = True
    base = valid[:, None, None] & np.isfinite(r2) & np.isfinite(sig)
    st = np.zeros((3, 3, 3), bool); st[1] = True
    src_acts = ACTS[src]
    out = {}
    combos = [(k, act, h) for k in KS for act in src_acts for h in HS[src]]
    for k, act, h in combos:
        mask = base & (r2 >= act) & (z > k) & (hmean >= h)
        if not mask.any():
            out[(k, act, h)] = None; continue
        lab, nl = ndimage.label(mask, structure=st)
        pos = np.array(ndimage.maximum_position(dfr, lab, np.arange(1, nl + 1)))
        tt = pos[:, 0]
        order = np.argsort(tt, kind='stable'); pos = pos[order]; tt = tt[order]
        px, py = x0 + pos[:, 1] + 0.5, y0 + pos[:, 2] + 0.5
        is_new = np.ones(len(pos), bool)
        for j in range(len(pos)):
            lo = np.searchsorted(tt, tt[j] - MERGE_MIN)
            hi = np.searchsorted(tt, tt[j])
            if hi > lo and (np.hypot(px[lo:hi] - px[j], py[lo:hi] - py[j]) <= DEDUP_KM).any():
                is_new[j] = False
        keep = is_new & scored[tt]
        if not keep.any():
            out[(k, act, h)] = None; continue
        p = pos[keep]; tk = tt[keep]
        rec = pd.DataFrame({'time_ns': mins[tk], 'cx': px[keep] + X[tk, 0], 'cy': py[keep] + X[tk, 1],
                            'r2': r2[tuple(p.T)], 'hmean': hmean[tuple(p.T)], 'after': after[tuple(p.T)]})
        out[(k, act, h)] = rec
    return out


def load():
    g0, lma = R.load_flashes()
    minutes = pd.DatetimeIndex(R.coverage_minutes(g0)).asi8
    gx, gy = (np.asarray(v) for v in RO._xy(g0.flash_lat, g0.flash_lon))
    lx, ly = (np.asarray(v) for v in RO._xy(lma.ctr_lat, lma.ctr_lon))
    DATA.update(minutes=minutes, glm=(g0.time.astype('int64').to_numpy(), gx, gy),
                lma=(lma.time.astype('int64').to_numpy(), lx, ly))
    DATA['motion'] = storm_motion(minutes)


def run_variant(variant, pool):
    f = OUT / f'alerts_{variant}.parquet'
    if f.exists():
        return pd.read_parquet(f)
    t0 = time.time()
    P = pieces(DATA['minutes'])
    res = pool.map(work, [(variant, p) for p in P], chunksize=1)
    rows = []
    for r in res:
        for (k, act, h), df in r.items():
            if df is not None:
                rows.append(df.assign(k=k, act=act, h=h))
    A = pd.concat(rows, ignore_index=True)
    A.to_parquet(f)
    print(f'  {variant}: {len(A)} alerts over all settings, {time.time() - t0:.0f} s', flush=True)
    return A


def best(rows, budget):
    return round(D.pod_at(D.pareto(pd.DataFrame(rows)), budget), 3)


def evaluate(alert_sets, truths, H):
    """alert_sets: name -> list of alert tables (one per setting). Returns rows name x truth x tol x budget."""
    out = []
    for name, sets in alert_sets.items():
        for tname, T in truths.items():
            for tol in (2, 5):
                # a setting with more alerts than 2 FA/h + all truth jumps cannot reach <= 2 FA/h: not scored
                sc = [D.score(A, T, H, tol_min=tol) if len(A) <= 2 * H + len(T) else dict(pod=0.0, fa_per_h=np.inf)
                      for A in sets]
                out.append(dict(detector=name, truth=tname, tol=tol, pod_1fa=best(sc, 1.0), pod_2fa=best(sc, 2.0),
                                n_truth=len(T)))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    load()
    v = DATA['motion']
    print('storm motion km/min: median speed %.2f, share zero %.2f' % (np.median(np.hypot(*v.T)), (np.hypot(*v.T) == 0).mean()), flush=True)
    H = D.active_hours()
    with Pool(NPROC) as pool:
        AL = {name: run_variant(name, pool) for name in VARIANTS}
    TJ = pd.read_parquet(D.CACHE / 'truth_jumps.parquet')
    truths = {d: TJ[TJ.definition == d].reset_index(drop=True) for d in ('schultz2', 'sustained2', 'obj2', 'obj2s')}
    k, act, h = TRUTH_COMBO
    g2 = AL[TRUTH_VARIANT].query('k == @k and act == @act and h == @h').reset_index(drop=True)
    truths['grid2'] = g2
    truths['grid2s'] = g2[g2.after >= 1.5 * g2.hmean].reset_index(drop=True)
    for a, b in (('grid2', 'schultz2'), ('grid2s', 'sustained2'), ('grid2', 'obj2')):
        ma, mb, _ = D.match_alerts(truths[a], truths[b])
        print(f'{a} ({len(truths[a])}) vs {b} ({len(truths[b])}): {ma.mean():.0%} of {a} match, {mb.mean():.0%} of {b} match')

    sets = {}
    for name, A in AL.items():
        sets[name] = [g for _, g in A.groupby(['k', 'act', 'h'])]
    # baselines on the 6-km GLM objects (same protocol)
    G = D.object_table().merge(pd.read_parquet(D.OBJ_PRED, columns=['time_ns', 'obj', 'lma']), on=['time_ns', 'obj'])
    SG, SL = D.prepare(G, 'glm_1m'), D.prepare(G, 'lma')
    sets['glm_objects'] = [D.alerts(SG, k, a) for k in D.KS for a in D.ACTS['glm']]
    sets['lma_objects'] = [D.alerts(SL, k, a) for k in D.KS for a in ACTS['lma']]
    res = evaluate(sets, truths, H)
    res.to_csv(OUT / 'summary.csv', index=False)
    piv = res.pivot_table(index='detector', columns=['tol', 'truth'], values='pod_1fa')
    pd.set_option('display.width', 250)
    print('\nPOD at <= 1 false alert per active hour (best setting, all storms)')
    print(piv.to_string())
    print('\nPOD at <= 2 false alerts per active hour')
    print(res.pivot_table(index='detector', columns=['tol', 'truth'], values='pod_2fa').to_string())
    (OUT / 'summary.json').write_text(json.dumps({'motion_median_kmmin': float(np.median(np.hypot(*v.T))),
                                                  'n_truth': {k: len(t) for k, t in truths.items()},
                                                  'pod_1fa': res.to_dict('records')}, indent=1))


if __name__ == '__main__':
    main()

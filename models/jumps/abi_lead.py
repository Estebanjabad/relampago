"""Does 1-minute GOES-16 cloud-top data show updraft growth before lightning jumps? (same tests as radar_lead /
radar_composite, on the hours with a 1-min mesoscale sector over the LMA domain)

ABI per radar cell and minute (abi1min.py grids, 1-km, parallax-corrected): footprint = the cell's 35-dBZ mask at its
nearest volume (radar_cells.py), grown 5 km, moved with the storm motion to the minute; ring = 5-15 km around it.
  tmin    coldest Tb in the footprint (C)          tp10    10th percentile Tb
  a38, a58, a68   footprint pixels colder than -38 / -58 / -68 C (km2)
  ot      overshooting-top contrast: median Tb of cold (< -38 C) ring pixels minus tmin (C; > 0 = core colder than anvil)
Changes: cool5/10/15 = tmin(t) - tmin(t-5/10/15) (negative = cooling), d10_a58 (log1p change), d10_ot.
1. Composite: lasting radar-tracked jumps (rad2s) vs controls matched on LMA rate (same selection as radar_composite.py,
   seed 0), 8-min bins -40..+16, change from the earliest bin <= -24 min; bootstrap 90% interval of the difference.
2. Prediction: the radar_lead.py samples (cell jump in the next 15 min; lead_samples_<truth>.parquet) restricted to issue
   times with ABI in t0-15..t0; ABI features at the last scan <= t0. LightGBM, 5-fold CV by storm group: GLM, ABI-1min,
   GLM + ABI-1min, radar, GLM + radar, GLM + ABI-1min + radar, LMA past; ROC AUC, average precision.
Outputs models/cache/jumps/radar/abi_lead.json, abi_composite.png, abi_cell_minute.parquet.
Run: python -P models/jumps/abi_lead.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import relampago_lib as R
import cluster_compare as CC
import grid_jumps as GJ
import radar_cells as RC
import radar_compare as RCmp
from radar_lead import RAD, per_minute_counts, window_mean

MIN = 60_000_000_000
OUT = RCmp.OUT
GRID = ROOT / 'abi_meso1min' / 'grid'
LAGS = np.arange(-40, 24, 8)
ABI = ['tmin', 'tp10', 'a38', 'a58', 'a68', 'ot']
G = {}


def disk(r):
    a = np.arange(-r, r + 1)
    return a[:, None] ** 2 + a[None, :] ** 2 <= r * r


DISK5, DISK15 = disk(5), disk(15)


def load_abi():
    t, g = [], []
    for f in sorted(GRID.glob('*.npz')):
        z = np.load(f); t.append(z['times'] // MIN * MIN); g.append(z['tb'])
    t = np.concatenate(t); g = np.concatenate(g)
    _, keep = np.unique(t, return_index=True)
    return t[keep], g[keep]


def cell_minutes(args):
    """ABI stats for one radar track over [first volume - 45, last volume + 20] minutes."""
    cell, vts, segs = args
    abi_t, motion_t, motion_v = G['abi_t'], G['motion_t'], G['motion_v']
    lo, hi = vts.min() - 45 * MIN, vts.max() + 20 * MIN
    a, b = np.searchsorted(abi_t, lo), np.searchsorted(abi_t, hi, side='right')
    if b == a:
        return []
    masks = {}
    rows = []
    for k in range(a, b):
        t = abi_t[k]
        j = int(np.argmin(np.abs(vts - t)))
        if j not in masks:
            lab = G['labs'][G['vt_index'][vts[j]]]
            m = lab == segs[j]
            ix, iy = np.nonzero(m)
            x0, x1, y0, y1 = max(ix.min() - 20, 0), min(ix.max() + 21, RC.NG), max(iy.min() - 20, 0), min(iy.max() + 21, RC.NG)
            sub = m[x0:x1, y0:y1]
            fp = ndimage.binary_dilation(sub, DISK5)
            ring = ndimage.binary_dilation(fp, DISK15) & ~fp
            masks[j] = (x0, y0, fp, ring)
        x0, y0, fp, ring = masks[j]
        i = min(np.searchsorted(motion_t, t), len(motion_t) - 1)
        dt = (t - vts[j]) / MIN
        sx, sy = int(round(motion_v[i, 0] * dt)), int(round(motion_v[i, 1] * dt))
        X0, Y0 = x0 + sx, y0 + sy
        nx, ny = fp.shape
        if X0 < 0 or Y0 < 0 or X0 + nx > RC.NG or Y0 + ny > RC.NG:
            continue
        tb = G['abi_g'][k][X0:X0 + nx, Y0:Y0 + ny].astype(np.float32)
        tb = np.where(tb > 0, tb / 2 - 100, np.nan)
        f = tb[fp]; f = f[np.isfinite(f)]
        if len(f) < 0.8 * fp.sum():
            continue
        r = tb[ring]; rc = r[np.isfinite(r) & (r < -38)]
        tmin = float(f.min())
        rows.append((cell, t, tmin, float(np.percentile(f, 10)), int((f < -38).sum()), int((f < -58).sum()), int((f < -68).sum()),
                     float(np.median(rc) - tmin) if len(rc) >= 10 else np.nan))
    return rows


def abi_table(C, vt, labs, minutes, mv):
    f = OUT / 'abi_cell_minute.parquet'
    if f.exists():
        return pd.read_parquet(f)
    G['abi_t'], G['abi_g'] = load_abi()
    G['labs'] = labs; G['vt_index'] = {v: i for i, v in enumerate(vt)}
    G['motion_t'], G['motion_v'] = minutes, mv
    tr = [(c, g.time_ns.to_numpy(), g.seg.to_numpy()) for c, g in C.groupby('cell')]
    with Pool(64) as pool:
        res = pool.map(cell_minutes, tr, chunksize=20)
    A = pd.DataFrame([r for rr in res for r in rr], columns=['cell', 'time_ns'] + ABI)
    A = A.sort_values(['cell', 'time_ns']).reset_index(drop=True)
    A.to_parquet(f)
    return A


def add_changes(A):
    L = A.set_index(['cell', 'time_ns'])
    def lagged(col, k):
        return L[col].reindex(pd.MultiIndex.from_arrays([A.cell, A.time_ns - k * MIN])).to_numpy()
    for k in (5, 10, 15):
        A[f'cool{k}'] = A.tmin - lagged('tmin', k)
    A['d10_a58'] = np.log1p(A.a58) - np.log1p(lagged('a58', 10))
    A['d10_ot'] = A.ot - lagged('ot', 10)
    return A


def main():
    vt, labs, C = RCmp.volumes()
    CC.load(); minutes = CC.DATA['minutes']; mv = GJ.storm_motion(minutes)
    A = add_changes(abi_table(C, vt, labs, minutes, mv))
    print(f'ABI cell-minutes: {len(A)} for {A.cell.nunique()} radar tracks', flush=True)
    out = {}

    # ---- 1. composite (events/controls exactly as radar_composite.py)
    lt, lx, ly = CC.DATA['lma']
    T = pd.read_parquet(OUT / 'truth_rad2s.parquet'); T2 = pd.read_parquet(OUT / 'truth_rad2.parquet')
    S = pd.read_parquet(OUT / 'radar_series.parquet'); S = S[S.hist_ok & S.r2.notna()]
    jt = T2.groupby('cell').time_ns.apply(np.array).to_dict()
    near = np.array([(jt.get(c) is not None) and bool((np.abs(jt[c] - t) <= 20 * MIN).any()) for c, t in zip(S.cell, S.time_ns)])
    Sc = S[~near]; rng = np.random.default_rng(0); ctrl = []
    r2j = S.set_index(['cell', 'time_ns']).r2.reindex(pd.MultiIndex.from_arrays([T.cell, T.time_ns])).to_numpy()
    for c, t, r in zip(T.cell, T.time_ns, r2j):
        cand = Sc[(Sc.cell != c) & Sc.r2.between(0.8 * r, 1.25 * r)] if np.isfinite(r) else Sc.iloc[:0]
        if len(cand):
            k = cand.iloc[rng.integers(len(cand))]; ctrl.append((int(k.cell), int(k.time_ns)))
    Ai = A.set_index('cell').sort_index()
    names = ['tmin', 'tp10', 'a38', 'a58', 'a68', 'ot']
    def curves(events):
        cur = {n: [] for n in names}
        for c, t in events:
            if c not in Ai.index:
                for n in names: cur[n].append(np.full(len(LAGS), np.nan))
                continue
            pc = Ai.loc[[c]]; dt = (pc.time_ns.to_numpy() - t) / MIN
            for n in names:
                x = pc[n].to_numpy(float)
                v = np.array([np.nanmean(x[(dt >= l) & (dt < l + 8)]) if ((dt >= l) & (dt < l + 8)).any() else np.nan for l in LAGS])
                fv = np.log1p(v) if n.startswith('a') else v
                e = np.flatnonzero((LAGS <= -24) & np.isfinite(fv))
                cur[n].append(fv - fv[e[0]] if len(e) else np.full(len(LAGS), np.nan))
        return {n: np.array(a) for n, a in cur.items()}
    Jc, Kc = curves(list(zip(T.cell, T.time_ns))), curves(ctrl)
    out['composite'] = {'lags_bin_start_min': LAGS.tolist(), 'q': {}}
    print('bins start', LAGS.tolist())
    for n in names:
        a, b = Jc[n], Kc[n]
        a = a[np.isfinite(a).sum(1) >= 4]; b = b[np.isfinite(b).sum(1) >= 4]
        if len(a) < 20 or len(b) < 20:
            print(n, 'too few events with ABI', len(a), len(b)); continue
        mj, mk = np.nanmedian(a, 0), np.nanmedian(b, 0)
        boot = [np.nanmedian(a[rng.integers(len(a), size=len(a))], 0) - np.nanmedian(b[rng.integers(len(b), size=len(b))], 0)
                for _ in range(500)]
        lo, hi = np.nanpercentile(boot, [5, 95], axis=0)
        sig = ''.join('+' if l > 0 else ('-' if h < 0 else '.') for l, h in zip(lo, hi))
        out['composite']['q'][n] = dict(jump=np.round(mj, 2).tolist(), control=np.round(mk, 2).tolist(), n_jump=len(a), n_control=len(b), sig=sig)
        print(f'{n:5s} jumps {len(a):3d} ctrl {len(b):3d} | jump {np.round(mj, 2).tolist()} | ctrl {np.round(mk, 2).tolist()} | diff {sig}')

    # ---- 2. prediction on the radar_lead samples with ABI coverage
    Ak = A.set_index(['cell', 'time_ns'])
    gkf = GroupKFold(n_splits=5)
    out['prediction'] = {}
    feats_abi = ['tmin', 'tp10', 'a38', 'a58', 'a68', 'ot', 'cool5', 'cool10', 'cool15', 'd10_a58', 'd10_ot']
    feats_glm = ['glm_5', 'glm_15_5', 'glm_trend']; feats_lma = ['lma_5', 'lma_15_5', 'lma_trend']
    feats_rad = RAD + [f'd{k}_{c}' for k in (1, 2) for c in RAD] + ['area_km2', 'd1_area']
    sets = {'GLM only': feats_glm, 'ABI-1min only': feats_abi, 'GLM + ABI-1min': feats_glm + feats_abi,
            'radar only': feats_rad, 'GLM + radar': feats_glm + feats_rad, 'GLM + ABI-1min + radar': feats_glm + feats_abi + feats_rad,
            'LMA past only (reference)': feats_lma}
    for tname in ('rad2', 'rad2s'):
        D = pd.read_parquet(OUT / f'lead_samples_{tname}.parquet')
        # ABI at the last scan <= t0 (within 2 min) of the same radar track
        vals = []
        for c, t0 in zip(D.cell, D.t0):
            row = None
            for k in range(0, 3):
                key = (c, t0 - k * MIN)
                if key in Ak.index:
                    row = Ak.loc[key, feats_abi].to_numpy(float); break
            vals.append(row if row is not None else np.full(len(feats_abi), np.nan))
        X = pd.DataFrame(np.array(vals), columns=feats_abi)
        D = pd.concat([D.reset_index(drop=True), X], axis=1)
        D = D[D.tmin.notna() & D.cool15.notna()].reset_index(drop=True)
        yy = D.y.to_numpy()
        res = {'samples': int(len(D)), 'positives': int(yy.sum()), 'base_rate': round(float(yy.mean()), 4),
               'storm_groups': int(D.cv_group.nunique())}
        single = {}
        for c in feats_abi:
            x = D[c].to_numpy(float); ok = np.isfinite(x)
            if ok.sum() > 100 and yy[ok].any() and not yy[ok].all():
                single[c] = round(float(roc_auc_score(yy[ok], x[ok])), 3)
        res['single_auc_abi'] = dict(sorted(single.items(), key=lambda kv: -abs(kv[1] - 0.5)))
        ns = min(5, D.cv_group.nunique())
        for sname, cols in sets.items():
            pred = np.zeros(len(D))
            for tr, te in GroupKFold(n_splits=ns).split(D, yy, D.cv_group):
                m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
                m.fit(D.loc[tr, cols], yy[tr]); pred[te] = m.predict_proba(D.loc[te, cols])[:, 1]
            res[sname] = {'auc': round(float(roc_auc_score(yy, pred)), 3), 'ap': round(float(average_precision_score(yy, pred)), 3)}
        out['prediction'][tname] = res
        print(f'\n== {tname} (hours with 1-min ABI): {res["samples"]} samples, {res["positives"]} jumps in next 15 min '
              f'(base rate {res["base_rate"]:.3f}), {res["storm_groups"]} storm groups')
        for sname in sets:
            print(f'  {sname:28s} ROC AUC {res[sname]["auc"]:.3f}  avg precision {res[sname]["ap"]:.3f}')
        print('  single ABI feature AUC:', res['single_auc_abi'])
    (OUT / 'abi_lead.json').write_text(json.dumps(out, indent=1, default=float))

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    q = out['composite']['q']
    fig, axs = plt.subplots(1, len(q), figsize=(4 * len(q), 3.6))
    for ax, (n, v) in zip(np.atleast_1d(axs), q.items()):
        ax.plot(LAGS + 4, v['jump'], 'r-o', ms=3, label=f'jumps ({v["n_jump"]})')
        ax.plot(LAGS + 4, v['control'], 'k-o', ms=3, label=f'controls ({v["n_control"]})')
        ax.axvline(0, color='r', ls=':'); ax.axhline(0, color='0.8'); ax.set_title(n); ax.legend(fontsize=7)
        ax.set_xlabel('min from jump')
    plt.tight_layout(); plt.savefig(OUT / 'abi_composite.png', dpi=80)


if __name__ == '__main__':
    main()

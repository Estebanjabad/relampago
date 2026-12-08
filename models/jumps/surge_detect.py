"""Surge DETECTION (not forecast): flag a surge from 5 min before to 5 min after the object's LMA rate visibly doubles.
Same storm objects, samples and surge episodes as surge.py (2x the last 10 min, >= 10/min). For each episode,
R = the first minute the 3-min mean LMA rate reaches 2x the last-10-min mean at onset (and >= 10/min).
Detection window = [onset - 5, R + 5]; an alert inside it detects the episode; an alert outside every window is wrong.
Detectors are trained on 'inside a window' with the same nested 5-fold storm CV, isotonic calibration and inner-CV
thresholds as surge.py. Models: glm_trend (logistic on GLM rate stats), gbm (all object features), gbm_rate (+ the flash-rate model's
estimate, nested), and two references
with the TRUE LMA history (impossible in practice): lma_only (logistic) and gbm_oracle (gbm + true history).
Run: python -P models/jumps/surge_detect.py  (oracle inputs from models/jumps/surge_oracle.py)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import surge as SG  # noqa: E402

MIN = SG.MIN; ROOT = SG.ROOT
OUT = SG.D.CACHE / 'surge_detect'; OUT.mkdir(parents=True, exist_ok=True)


class Det:
    def __init__(self, E, W, H):
        self.seg, self.t, self.H = E.seg.to_numpy(), E.time_ns.to_numpy(), H
        self.W = W                                   # DataFrame seg, a, b, R (ns), one row per episode
        self.bys = {s: g for s, g in W.groupby('seg')}
        inside = np.zeros(len(E), bool)
        for s, g in self.bys.items():
            m = self.seg == s
            for a, b in zip(g.a, g.b):
                inside[m] |= (self.t[m] >= a) & (self.t[m] <= b)
        self.inside = inside

    def at(self, keep):
        wrong = int((~self.inside[keep]).sum()); delays = []
        sk, tk = self.seg[keep], self.t[keep]
        for s in np.unique(sk):
            g = self.bys.get(s)
            if g is None:
                continue
            ts = tk[sk == s]
            for a, b, R in zip(g.a, g.b, g.R):
                hit = ts[(ts >= a) & (ts <= b)]
                if len(hit):
                    delays.append((hit.min() - R) / MIN)
        return wrong / self.H, len(delays) / max(1, len(self.W)), np.array(delays)

    def curve(self, p):
        rows = [(thr, *self.at(SG.alert_rows(self.seg, self.t, p, thr))[:2]) for thr in SG.THRS]
        return pd.DataFrame(rows, columns=['thr', 'wrong_per_h', 'pod'])


def windows(E, Ob):
    EP = SG.episodes(E); past = E.set_index(['seg', 'time_ns']).past; cell = E.groupby('seg').cell.first()
    rows, nores = [], 0
    for s, st in zip(EP.seg, EP.start):
        r = Ob.reindex(pd.MultiIndex.from_arrays([[cell[s]] * 25, st + np.arange(-2, 23) * MIN])).fillna(0).to_numpy()
        m3 = np.convolve(r, np.ones(3) / 3, 'valid')
        hit = np.flatnonzero((m3 >= SG.RATIO * past.get((s, st), np.nan)) & (m3 >= SG.MIN_RATE))
        R = st + (hit[0] if len(hit) else 10) * MIN; nores += not len(hit)
        rows.append((s, st - 5 * MIN, R + 5 * MIN, R, st))
    W = pd.DataFrame(rows, columns=['seg', 'a', 'b', 'R', 'onset'])
    print(f'episodes {len(W)}; rate reaches 2x a median {np.median((W.R - W.onset) / MIN):.0f} min after onset '
          f'({nores} never within 20 min -> onset + 10)', flush=True)
    return W


def main():
    S, base = SG.build()
    X = pd.read_parquet(ROOT / 'models/cache/jumps/surge_oracle/oracle_lma_past.parquet'); orc = [c for c in X.columns if c.startswith('or_')]
    S = S.merge(X, on=['cell', 'time_ns'], how='left')
    E = S[S.eligible].sort_values(['seg', 'time_ns']).reset_index(drop=True)
    E['g_logr2'] = np.log1p(E.g_r2)
    Ob = pd.read_parquet(ROOT / 'models/cache/paper_link6/objects.parquet', columns=['obj', 'time_ns', 'lma']).set_index(['obj', 'time_ns']).lma
    W = windows(E, Ob)
    reg = pd.read_parquet(SG.D.CACHE / 'region_lma.parquet')
    mt = pd.read_parquet(ROOT / 'models/cache/paper_link6/minute_table.parquet', columns=['time', 'cv_group'])
    fmap = pd.read_csv(SG.D.CACHE / 'outer_folds.csv', dtype={'cv_group': str}).set_index('cv_group').fold
    reg['fold'] = reg.time.map(mt.set_index('time').cv_group).map(fmap).fillna(-1).astype(int)
    Hf = {k: float(((reg.r2 >= 10) & (reg.fold == k)).sum() / 60) for k in range(5)}; H = sum(Hf.values())
    DA = Det(E, W, H); y = DA.inside; fold = E.fold.to_numpy()
    print(f'object-minutes {len(E)}, inside a detection window {y.mean():.3f}, active hours {H:.0f}', flush=True)
    import classifier as CL
    key = pd.MultiIndex.from_frame(E[['cell', 'time_ns']])
    rate = {}
    for k in range(5):                               # flash-rate estimate from abl_jnest<k>, never trained on fold k
        f = CL.add_pred(S, k); f.index = pd.MultiIndex.from_frame(S[['cell', 'time_ns']])
        rate[k] = f.reindex(key).reset_index(drop=True)
    rcols = list(rate[0].columns)
    sets = {'glm_trend': ('log', ['g_logr2', 'g_rise10', 'g_rise4', 'g_z_floor']), 'gbm': ('gbm', base),
            'gbm_rate': ('gbm', base + rcols),
            'lma_only': ('log', orc), 'gbm_oracle': ('gbm', base + orc)}
    cal = {k: np.full(len(E), np.nan) for k in sets}; alerts = {(k, b): [] for k in sets for b in (0.5, 1.0, 2.0)}
    for k in range(5):
        va = fold == k; tr = ~va
        E[rcols] = rate[k][rcols].to_numpy(); Etr = E[tr].reset_index(drop=True)
        Wtr = W[W.seg.isin(set(Etr.seg))]; DT = Det(Etr, Wtr, H - Hf[k]); ytr = DT.inside; ftr = fold[tr]
        for name, (kind, cols) in sets.items():
            inner = np.full(tr.sum(), np.nan)
            for j in [f for f in range(5) if f != k]:
                iv = ftr == j
                inner[iv] = SG.fit_predict(kind, Etr.loc[~iv, cols], ytr[~iv], Etr.loc[iv, cols])
            iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(inner, ytr)
            cal[name][va] = iso.predict(SG.fit_predict(kind, Etr[cols], ytr, E.loc[va, cols]))
            cur = DT.curve(iso.predict(inner)); idx = np.flatnonzero(va)
            for b in (0.5, 1.0, 2.0):
                thr = SG.pick_threshold(cur, b)
                alerts[(name, b)].append(idx[SG.alert_rows(DA.seg[va], DA.t[va], cal[name][va], thr)])
        print(f'  fold {k} done', flush=True)
    res = {'episodes': len(W), 'active_hours': round(H, 1), 'models': {}}
    print(f'\n{"model":11s}  AUC  | budget: wrong/h, detected, by R, by R+2, by R+5, median delay (min after 2x)')
    for name in sets:
        r = {'auc': round(float(roc_auc_score(y, cal[name])), 3)}; line = f'{name:11s} {r["auc"]:.3f} |'
        for b in (0.5, 1.0, 2.0):
            w, pod, d = DA.at(np.sort(np.concatenate(alerts[(name, b)])))
            r[f'op_{b:g}'] = dict(wrong_per_h=round(w, 2), detected=round(pod, 3),
                                  by_R=round(float(np.sum(d <= 0) / len(W)), 3), by_R2=round(float(np.sum(d <= 2) / len(W)), 3),
                                  by_R5=round(float(np.sum(d <= 5) / len(W)), 3), median_delay=float(np.median(d)) if len(d) else None)
            o = r[f'op_{b:g}']
            line += f' {b:g}/h: {w:.2f} {pod:.2f} ({o["by_R"]:.2f} {o["by_R2"]:.2f} {o["by_R5"]:.2f}) {o["median_delay"]:+.0f}m |'
        res['models'][name] = r; print(line, flush=True)
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    pd.DataFrame({'seg': E.seg, 'cell': E.cell, 'time_ns': E.time_ns, 'inside': y, **{f'p_{k}': v for k, v in cal.items()}}).to_parquet(OUT / 'oof.parquet')


if __name__ == '__main__':
    main()

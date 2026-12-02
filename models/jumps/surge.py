"""Lightning-surge forecasting: P(the storm object's LMA flash rate surges in the next 10 min), per 6-km GLM object-minute.

Label at object-minute t (truth = LMA flashes assigned to the object, the flash-rate estimator's target):
  past = mean LMA rate over t-9..t, fut = mean over t+1..t+10 (minutes after the object ends count as 0)
  surge = fut >= RATIO * past and fut >= MIN_RATE
Samples: object age >= 10 min in an unbroken segment, >= 3 GLM flashes in its 10-min window, outer-fold storm group
known; excluded when the object is flagged as merged anywhere in t-9..t+10, or ends in t+1..t+10 next to a merged object
(<= 20 km, next minute): a merge doubles a rate without any storm change.
Surge episode = consecutive surge minutes of one object segment; its onset = first such minute.
Forecasters (nested 5-fold storm CV, outer_folds.csv; the estimator's rate comes from abl_jnest<k>, never trained on fold k):
  glm_trend    logistic on the object's GLM rate statistics (log rate, rise vs last 10 / 4 min, z)
  model_trend  logistic on the same statistics of the estimator's predicted LMA rate
  gbm_nopred   LightGBM on all object features (GLM, flash size/energy, L2, ABI footprint, geometry) + GLM rule stats
  gbm_all      gbm_nopred + estimator rate statistics
  lma_past     logistic on the TRUE LMA past (reference, not available operationally)
Scores: ROC AUC, average precision, Brier skill score vs the training-fold base rate; reliability (deciles);
events: alerts = upward crossings of a probability threshold (10-min cooldown per object); an alert is correct if a surge
minute of the same object lies within +-5 min; an episode is warned if an alert falls in [onset - 5, last surge minute];
POD of episodes at <= 1 and 2 wrong alerts per active hour (best threshold over all storms).
v2 (2026-12-02): probabilities calibrated by isotonic regression fitted on inner-CV predictions of the training folds;
alert thresholds chosen on the training folds (<= 1 / 2 wrong alerts per active hour of training storms) and applied
unchanged to the outer fold (operating point); lead = first alert to the minute the 3-min LMA mean reaches RATIO x.
Models v2: glm_trend, gbm_nopred, lma_past (+ gbm_extra with SURGE_EXTRA). v1 (all-storm best thresholds): models/recovered/surge_v1.py.
Outputs models/cache/jumps/surge/r<RATIO>_m<MIN_RATE>[_TAG]/{summary.json, oof.parquet}.
Run: python -P models/jumps/surge.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.spatial import cKDTree

import jumps as J
import detect as D
import classifier as CL

MIN = J.MIN
RATIO = float(os.environ.get('SURGE_RATIO', 2.0))
MIN_RATE = float(os.environ.get('SURGE_MIN_RATE', 10.0))
EXTRA = os.environ.get('SURGE_EXTRA', '')            # parquet (cell, time_ns, features): adds model gbm_extra
EXTRA_ONLY = os.environ.get('SURGE_EXTRA_ONLY', '') == '1'   # restrict samples to rows where the first extra feature exists
TAG = os.environ.get('SURGE_TAG', '')
OUT = D.CACHE / 'surge' / (f'r{RATIO:g}_m{MIN_RATE:g}' + (f'_{TAG}' if TAG else ''))
H_MIN = 10
THRS = np.round(np.concatenate([np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.95, 0.025)]), 3)


def window_sums(S, col, a, b):
    """sum of col over rows t+a..t+b of the same segment (missing rows = 0), per row."""
    out = np.zeros(len(S))
    v = S[col].to_numpy(float); seg = S.seg.to_numpy(); t = S.time_ns.to_numpy()
    key = pd.Series(np.arange(len(S)), index=pd.MultiIndex.from_arrays([seg, t]))
    for k in range(a, b + 1):
        j = key.reindex(pd.MultiIndex.from_arrays([seg, t + k * MIN])).to_numpy()
        ok = np.isfinite(j)
        out[ok] += v[j[ok].astype(int)]
    return out


def build():
    S, base = CL.base_table()
    O = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'objects.parquet', columns=['obj', 'time_ns', 'lma'])
    S = S.merge(O, left_on=['cell', 'time_ns'], right_on=['obj', 'time_ns'], how='left', suffixes=('', '_o'))
    S['lma'] = S.lma.fillna(0)
    S['age_seg'] = S.groupby('seg').cumcount()
    S['past'] = window_sums(S, 'lma', -9, 0) / 10
    S['fut'] = window_sums(S, 'lma', 1, 10) / 10
    S['past_prev5'] = window_sums(S, 'lma', -9, -5) / 5
    S['past_last5'] = window_sums(S, 'lma', -4, 0) / 5
    S['glm_win'] = window_sums(S, 'glm_1m', -9, 0)
    mg = window_sums(S.assign(mf=S.merged.astype(float)), 'mf', -9, 10) > 0
    # object ends within t+1..t+10 next to a merged object
    last = S.groupby('seg').tail(1)
    nxt = S[S.merged][['time_ns', 'cx', 'cy']]
    byt = {t: g[['cx', 'cy']].to_numpy() for t, g in nxt.groupby('time_ns')}
    absorbed_seg = set()
    for sg, t, x, y in zip(last.seg, last.time_ns, last.cx, last.cy):
        p = byt.get(t + MIN)
        if p is not None and (np.hypot(p[:, 0] - x, p[:, 1] - y) <= 20).any():
            absorbed_seg.add(sg)
    seg_end = S.groupby('seg').time_ns.transform('max')
    ends_soon = (seg_end > S.time_ns) & (seg_end <= S.time_ns + 10 * MIN) & S.seg.isin(absorbed_seg)
    fold = pd.read_csv(D.CACHE / 'outer_folds.csv', dtype={'cv_group': str}).set_index('cv_group').fold
    S['fold'] = S.cv_group.map(fold).fillna(-1).astype(int)
    S['eligible'] = (S.age_seg >= H_MIN - 1) & (S.glm_win >= 3) & (S.fold >= 0) & ~mg & ~ends_soon
    S['y'] = (S.fut >= RATIO * S.past) & (S.fut >= MIN_RATE)
    S['lma_rise'] = np.log1p(S.past_last5) - np.log1p(S.past_prev5)
    return S, base


def episodes(E):
    """E: eligible rows sorted by seg, time. Returns DataFrame seg, start, end of consecutive surge minutes."""
    y = E.y.to_numpy(); seg = E.seg.to_numpy(); t = E.time_ns.to_numpy()
    rows, i = [], 0
    while i < len(E):
        if y[i]:
            j = i
            while j + 1 < len(E) and y[j + 1] and seg[j + 1] == seg[i] and t[j + 1] - t[j] == MIN:
                j += 1
            rows.append((seg[i], t[i], t[j])); i = j + 1
        else:
            i += 1
    return pd.DataFrame(rows, columns=['seg', 'start', 'end'])


def alert_rows(seg, t, p, thr):
    """upward crossings of thr per object segment, 10-min cooldown -> row indices"""
    on = p >= thr
    prev = np.r_[False, on[:-1]] & (np.r_[-1, seg[:-1]] == seg) & (t - np.r_[0, t[:-1]] == MIN)
    keep, last = [], {}
    for i in np.flatnonzero(on & ~prev):
        if seg[i] in last and t[i] - last[seg[i]] < 10 * MIN:
            continue
        keep.append(i); last[seg[i]] = t[i]
    return np.array(keep, int)


class Events:
    """event scoring on a subset of eligible rows (sorted by seg, time)"""
    def __init__(self, E, H):
        self.seg, self.t, self.H = E.seg.to_numpy(), E.time_ns.to_numpy(), H
        y = E.y.to_numpy()
        ys = pd.Series(True, index=pd.MultiIndex.from_arrays([self.seg[y], self.t[y]]))
        near = np.zeros(len(E), bool)
        for k in range(-5, 6):
            near |= ys.reindex(pd.MultiIndex.from_arrays([self.seg, self.t + k * MIN])).notna().to_numpy()
        self.near = near
        self.EP = episodes(E)
        self.ep = {s: (g.start.to_numpy(), g.end.to_numpy()) for s, g in self.EP.groupby('seg')}

    def at(self, keep):
        wrong = int((~self.near[keep]).sum())
        warned = []
        sk, tk = self.seg[keep], self.t[keep]
        for s in np.unique(sk):
            e = self.ep.get(s)
            if e is None:
                continue
            ts = tk[sk == s]
            for st, en in zip(*e):
                a = ts[(ts >= st - 5 * MIN) & (ts <= en)]
                if len(a):
                    warned.append((s, st, a.min()))
        return wrong / self.H, len(warned) / max(1, len(self.EP)), warned

    def curve(self, p):
        rows = []
        for thr in THRS:
            w, pod, _ = self.at(alert_rows(self.seg, self.t, p, thr))
            rows.append((thr, w, pod))
        return pd.DataFrame(rows, columns=['thr', 'wrong_per_h', 'pod'])


def pick_threshold(cur, budget):
    ok = cur[cur.wrong_per_h <= budget]
    return float(ok.sort_values(['pod', 'thr'], ascending=[False, True]).thr.iloc[0]) if len(ok) else float(THRS[-1])


def lead_times(warned, E, O):
    """minutes from the first alert to the minute the object's 3-min mean LMA rate reaches 2x (RATIO x) its last-10-min
    mean at the episode onset and >= MIN_RATE"""
    past = E.set_index(['seg', 'time_ns']).past; cell = E.groupby('seg').cell.first()
    out = []
    for s, st, a in warned:
        r = O.reindex(pd.MultiIndex.from_arrays([[cell[s]] * 25, st + np.arange(-2, 23) * MIN])).fillna(0).to_numpy()
        m3 = np.convolve(r, np.ones(3) / 3, 'valid')
        hit = np.flatnonzero((m3 >= RATIO * past.get((s, st), np.nan)) & (m3 >= MIN_RATE))
        if len(hit):
            out.append((st + hit[0] * MIN - a) / MIN)
    return np.array(out)


def logistic():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def fit_predict(kind, Xtr, ytr, Xte):
    if kind == 'log':
        return logistic().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return lgb.LGBMClassifier(**CL.GBM, random_state=0).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def main():
    from sklearn.isotonic import IsotonicRegression
    OUT.mkdir(parents=True, exist_ok=True)
    S, base = build()
    if EXTRA:
        X_ = pd.read_parquet(EXTRA)
        extra = [c for c in X_.columns if c not in ('cell', 'time_ns')]
        S = S.merge(X_, on=['cell', 'time_ns'], how='left')
        if EXTRA_ONLY:
            S['eligible'] &= S[extra[0]].notna()          # covered by the extra data (first column); others may be NaN
    E = S[S.eligible].sort_values(['seg', 'time_ns']).reset_index(drop=True)
    E['g_logr2'] = np.log1p(E.g_r2); E['lma_logpast'] = np.log1p(E.past)
    y = E.y.to_numpy(); fold = E.fold.to_numpy()
    reg = pd.read_parquet(D.CACHE / 'region_lma.parquet')
    mt = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'minute_table.parquet', columns=['time', 'cv_group'])
    fmap = pd.read_csv(D.CACHE / 'outer_folds.csv', dtype={'cv_group': str}).set_index('cv_group').fold
    reg['fold'] = reg.time.map(mt.set_index('time').cv_group).map(fmap).fillna(-1).astype(int)
    Hf = {k: float(((reg.r2 >= 10) & (reg.fold == k)).sum() / 60) for k in range(5)}
    H = sum(Hf.values())
    EVall = Events(E, H)
    print(f'surge = next-10-min LMA >= {RATIO:g}x last 10 min and >= {MIN_RATE:g}/min; eligible object-minutes {len(E)}, '
          f'surge minutes {y.sum()} ({y.mean():.3f}), episodes {len(EVall.EP)} ({len(EVall.EP) / H:.2f} per active hour), '
          f'{E.cv_group.nunique()} storm groups', flush=True)
    sets = {'glm_trend': ('log', ['g_logr2', 'g_rise10', 'g_rise4', 'g_z_floor']),
            'gbm_nopred': ('gbm', base), 'lma_past': ('log', ['lma_logpast', 'lma_rise'])}
    if EXTRA:
        sets['gbm_extra'] = ('gbm', base + extra)
    Ob = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'objects.parquet', columns=['obj', 'time_ns', 'lma']).set_index(['obj', 'time_ns']).lma
    res = {'definition': dict(ratio=RATIO, min_rate=MIN_RATE, horizon_min=10), 'samples': int(len(E)),
           'surge_minutes': int(y.sum()), 'base_rate': round(float(y.mean()), 4), 'episodes': int(len(EVall.EP)),
           'active_hours': round(H, 1), 'models': {}}
    cal = {k: np.full(len(E), np.nan) for k in sets}
    alerts = {(k, b): [] for k in sets for b in (1.0, 2.0)}
    thr_used = {(k, b): [] for k in sets for b in (1.0, 2.0)}
    clim = np.zeros(len(E))
    for k in range(5):
        va = fold == k; tr = ~va
        clim[va] = y[tr].mean()
        Etr = E[tr].reset_index(drop=True); EVtr = Events(Etr, H - Hf[k])
        for name, (kind, cols) in sets.items():
            inner = np.full(tr.sum(), np.nan); ftr = fold[tr]
            for j in [f for f in range(5) if f != k]:
                iv = ftr == j
                inner[iv] = fit_predict(kind, Etr.loc[~iv, cols], y[tr][~iv], Etr.loc[iv, cols])
            iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(inner, y[tr])
            raw = fit_predict(kind, Etr[cols], y[tr], E.loc[va, cols])
            cal[name][va] = iso.predict(raw)
            cur = EVtr.curve(iso.predict(inner))
            idx_va = np.flatnonzero(va)
            for b in (1.0, 2.0):
                thr = pick_threshold(cur, b); thr_used[(name, b)].append(thr)
                keep = alert_rows(EVall.seg[va], EVall.t[va], cal[name][va], thr)
                alerts[(name, b)].append(idx_va[keep])
        print(f'  fold {k} done', flush=True)
    bsc = np.mean((clim - y) ** 2)
    print(f'\n{"model":11s} {"AUC":>6s} {"AP":>6s} {"BSS":>6s} | operating point (inner-CV threshold): <=1 wrong/h: wrong/h, POD, lead | <=2: wrong/h, POD, lead')
    for name in sets:
        p = cal[name]
        r = {'auc': round(float(roc_auc_score(y, p)), 3), 'ap': round(float(average_precision_score(y, p)), 3),
             'bss': round(float(1 - np.mean((p - y) ** 2) / bsc), 3)}
        bins = np.array([0, .01, .02, .05, .1, .2, .3, .5, 1.0001])
        b = np.digitize(p, bins) - 1
        r['reliability'] = [[round(float(p[b == i].mean()), 3), round(float(y[b == i].mean()), 3), int((b == i).sum())]
                            for i in range(len(bins) - 1) if (b == i).any()]
        line = f'{name:11s} {r["auc"]:6.3f} {r["ap"]:6.3f} {r["bss"]:6.3f} |'
        for bud in (1.0, 2.0):
            keep = np.sort(np.concatenate(alerts[(name, bud)]))
            w, pod, warned = EVall.at(keep)
            L = lead_times(warned, E, Ob)
            r[f'op_{bud:g}'] = dict(thresholds=thr_used[(name, bud)], wrong_per_h=round(w, 2), pod=round(pod, 3),
                                    lead_median=float(np.median(L)) if len(L) else None,
                                    lead_ge5=round(float(np.mean(L >= 5)), 2) if len(L) else None)
            line += f' {w:5.2f} {pod:5.2f} {np.median(L) if len(L) else np.nan:4.0f}m ({np.mean(L >= 5) if len(L) else 0:.2f}>=5) |'
        res['models'][name] = r
        print(line)
    print('reliability gbm_nopred [mean forecast, observed, n]:', res['models']['gbm_nopred']['reliability'])
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    keep1 = np.sort(np.concatenate(alerts[('gbm_nopred', 1.0)]))
    al = np.zeros(len(E), bool); al[keep1] = True
    pd.DataFrame({'seg': E.seg, 'cell': E.cell, 'time_ns': E.time_ns, 'cx': E.cx, 'cy': E.cy, 'cv_group': E.cv_group,
                  'y': y, 'fut': E.fut, 'past': E.past, 'lma': E.lma, 'glm_1m': E.glm_1m, 'alert_gbm_1fa': al,
                  **{f'p_{k}': v for k, v in cal.items()}}).to_parquet(OUT / 'oof.parquet')


if __name__ == '__main__':
    main()

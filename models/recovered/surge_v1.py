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
Outputs models/cache/jumps/surge/{summary.json, oof.parquet}.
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
OUT = D.CACHE / 'surge'
RATIO = float(os.environ.get('SURGE_RATIO', 2.0))
MIN_RATE = float(os.environ.get('SURGE_MIN_RATE', 10.0))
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


def event_scores(E, p, EP, H):
    seg, t = E.seg.to_numpy(), E.time_ns.to_numpy()
    ysurge = pd.Series(True, index=pd.MultiIndex.from_arrays([seg[E.y.to_numpy()], t[E.y.to_numpy()]]))
    near = np.zeros(len(E), bool)
    for k in range(-5, 6):
        near |= ysurge.reindex(pd.MultiIndex.from_arrays([seg, t + k * MIN])).fillna(False).to_numpy(bool)
    ep_by_seg = {s: g for s, g in EP.groupby('seg')}
    rows = []
    prev_seg = np.r_[-1, seg[:-1]]; prev_t = np.r_[0, t[:-1]]
    for thr in THRS:
        on = p >= thr
        prev_on = np.r_[False, on[:-1]] & (prev_seg == seg) & (t - prev_t == MIN)
        cand = np.flatnonzero(on & ~prev_on)
        keep, last = [], {}
        for i in cand:
            if seg[i] in last and t[i] - last[seg[i]] < 10 * MIN:
                continue
            keep.append(i); last[seg[i]] = t[i]
        keep = np.array(keep, int)
        wrong = int((~near[keep]).sum()) if len(keep) else 0
        hit = 0
        al = pd.DataFrame({'seg': seg[keep], 't': t[keep]})
        for s, g in al.groupby('seg'):
            e = ep_by_seg.get(s)
            if e is None:
                continue
            for st, en in zip(e.start, e.end):
                hit += int(((g.t >= st - 5 * MIN) & (g.t <= en)).any())
        rows.append(dict(thr=thr, alerts=len(keep), wrong_per_h=wrong / H, pod=hit / max(1, len(EP))))
    df = pd.DataFrame(rows)
    out = {}
    for b in (1.0, 2.0):
        ok = df[df.wrong_per_h <= b]
        out[f'pod_{b:g}fa'] = round(float(ok.pod.max()), 3) if len(ok) else 0.0
    return out


def logistic():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S, base = build()
    E = S[S.eligible].sort_values(['seg', 'time_ns']).reset_index(drop=True)
    E['g_logr2'] = np.log1p(E.g_r2)
    y = E.y.to_numpy()
    EP = episodes(E)
    H = D.active_hours()
    print(f'surge = next-10-min LMA >= {RATIO:g}x last 10 min and >= {MIN_RATE:g}/min; eligible object-minutes {len(E)}, '
          f'surge minutes {y.sum()} ({y.mean():.3f}), episodes {len(EP)} ({len(EP) / H:.1f} per active hour), '
          f'{E.cv_group.nunique()} storm groups', flush=True)
    sets = {'glm_trend': ('log', ['g_logr2', 'g_rise10', 'g_rise4', 'g_z_floor']),
            'model_trend': ('log', ['p_logr2', 'p_rise10', 'p_rise4', 'p_z_floor']),
            'gbm_nopred': ('gbm', base), 'gbm_all': ('gbm', base + ['P']),
            'lma_past': ('log', ['lma_logpast', 'lma_rise'])}
    E['lma_logpast'] = np.log1p(E.past)
    oof = {k: np.full(len(E), np.nan) for k in sets}
    bs_clim = np.zeros(len(E))
    for k in range(5):
        va = (E.fold == k).to_numpy(); tr = ~va
        Pk = CL.add_pred(S, k).loc[S.eligible.to_numpy()]
        Pk = Pk.set_index(pd.MultiIndex.from_frame(S.loc[S.eligible, ['seg', 'time_ns']])).reindex(
            pd.MultiIndex.from_frame(E[['seg', 'time_ns']]))
        Pk.index = E.index
        Pk['p_logr2'] = np.log1p(Pk.p_r2)
        X = pd.concat([E, Pk], axis=1)
        pcols = list(Pk.columns)
        bs_clim[va] = y[tr].mean()
        for name, (kind, cols) in sets.items():
            cols = [c for c in cols if c != 'P'] + (pcols if 'P' in cols else [])
            if kind == 'log':
                m = logistic().fit(X.loc[tr, cols], y[tr]); oof[name][va] = m.predict_proba(X.loc[va, cols])[:, 1]
            else:
                m = lgb.LGBMClassifier(**CL.GBM, random_state=0).fit(X.loc[tr, cols], y[tr])
                oof[name][va] = m.predict_proba(X.loc[va, cols])[:, 1]
        print(f'  fold {k} done', flush=True)
    res = {'definition': dict(ratio=RATIO, min_rate=MIN_RATE, horizon_min=10), 'samples': int(len(E)),
           'surge_minutes': int(y.sum()), 'base_rate': round(float(y.mean()), 4), 'episodes': int(len(EP)),
           'active_hours': round(H, 1), 'models': {}}
    bsc = np.mean((bs_clim - y) ** 2)
    print(f'\n{"model":12s} {"AUC":>6s} {"AP":>6s} {"BSS":>6s} {"POD@1FA/h":>10s} {"POD@2FA/h":>10s}')
    for name, p in oof.items():
        r = {'auc': round(float(roc_auc_score(y, p)), 3), 'ap': round(float(average_precision_score(y, p)), 3),
             'bss': round(float(1 - np.mean((p - y) ** 2) / bsc), 3)}
        r.update(event_scores(E, p, EP, H))
        q = pd.qcut(p, 10, duplicates='drop')
        r['reliability'] = pd.DataFrame({'p': p, 'y': y}).groupby(q, observed=True).mean().round(3).values.tolist()
        res['models'][name] = r
        print(f'{name:12s} {r["auc"]:6.3f} {r["ap"]:6.3f} {r["bss"]:6.3f} {r["pod_1fa"]:10.3f} {r["pod_2fa"]:10.3f}')
    print('\nreliability gbm_all (mean forecast, observed frequency) by decile:', res['models']['gbm_all']['reliability'])
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    pd.DataFrame({'seg': E.seg, 'cell': E.cell, 'time_ns': E.time_ns, 'y': y, 'fut': E.fut, 'past': E.past,
                  **{f'p_{k}': v for k, v in oof.items()}}).to_parquet(OUT / 'oof.parquet')


if __name__ == '__main__':
    main()

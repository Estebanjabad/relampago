"""Surge, rise and nowcast models across sites: does training on Houston + RELAMPAGO storms help?

Both sites from the same pipeline tables (objects.parquet: 6-km link GLM objects, LMA target with the Houston flash rule
>= 10 sources with chi2 <= 1). Definitions as models/jumps/surge.py, per object-minute:
  past / fut   object's mean LMA rate over t-9..t / t+1..t+10
  surge        fut >= RATIO x past and fut >= MIN_RATE (default 2x, 10/min)
  eligible     object age >= 10 min, >= 3 GLM flashes in its 10-min window, no merge in t-9..t+10, not absorbed by a
               neighbour within t+1..t+10. Merge proxy (the pipeline tracker keeps no merge log): an object with >= 3
               GLM flashes in its window ends, and a neighbour within 20 km gains >= half of them in its 10-min window
               at the next minute -> that neighbour absorbed it.
Models (LightGBM; inputs: the pipeline's object features without the LMA-network inputs, GLM rate-trend statistics, age)
  surge    classifier (as surge.py)            -> AUC, AP, AUC on big objects (>= 20 GLM flashes in 10 min),
                                                  share of surge episodes warned at <= 1 wrong alert per active hour
  rise     regression of z = log((fut+1)/(past+1))  -> R2
  nowcast  regression of log1p(fut)            -> typical error factor exp(mean |log1p error|), R2
Training sets per target site S (other site X), 5-fold storm-group CV on S (same folds as transfer.py):
  within | pooled (X + S training folds) | pooled_site (+ site input) | transfer (X only).
Alert thresholds: the best point at <= 1 wrong/h of each arm's own curve on S (the same rule for every arm, so the arms
compare fairly; absolute values are slightly optimistic). Storm-bootstrap CIs of pooled - within.
Output models/houston/surge_sites/{summary.json, oof_<site>.parquet}.
Run: python -E -P models/houston/surge_sites.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'models' / 'jumps')); sys.path.insert(0, str(ROOT / 'models')); sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'relampago_final_model'))
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from relampago import model as M

HERE = Path(__file__).resolve().parent
OUT = HERE / 'surge_sites'
DIRS = {'houston': Path.home() / 'houston_work' / 'tables' / 'train',
        'relampago': Path.home() / 'relampago_p10_work' / 'tables' / 'train'}
MIN = 60_000_000_000
RATIO = float(os.environ.get('SURGE_RATIO', 2.0)); MIN_RATE = float(os.environ.get('SURGE_MIN_RATE', 10.0))
NFOLD = 5
THRS = np.round(np.concatenate([np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.95, 0.025)]), 3)
GBC = dict(objective='binary', learning_rate=0.03, n_estimators=400, num_leaves=15, min_child_samples=100,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=32, verbosity=-1)
GBR = dict(GBC, objective='regression')
FEATS = [f for f in M.F_ABI if not f.startswith('net_nst')] + ['g_r2', 'g_dfrdt', 'g_sigma', 'g_z_floor', 'g_rise10', 'g_rise4', 'age']


def shifted(S, col, k):
    """value of col at t + k min in the same object (NaN if that minute is missing)"""
    key = pd.Series(np.arange(len(S)), index=pd.MultiIndex.from_arrays([S.obj.to_numpy(), S.time_ns.to_numpy()]))
    j = key.reindex(pd.MultiIndex.from_arrays([S.obj.to_numpy(), S.time_ns.to_numpy() + k * MIN])).to_numpy()
    out = np.full(len(S), np.nan); ok = np.isfinite(j); out[ok] = S[col].to_numpy(float)[j[ok].astype(int)]
    return out


def wsum(S, col, a, b):
    return sum(np.nan_to_num(shifted(S, col, k)) for k in range(a, b + 1))


def object_feats(O):
    """O: pipeline object rows sorted by obj, time_ns (one object's minutes contiguous). Adds the surge inputs that are
    not pipeline features (age, GLM rate-trend statistics) and the causal merge flags: merged (this object absorbed
    another at this minute), absorbed (the object's last minute, when a neighbour took over its flashes).
    Shared by training (build) and the live runner (models/live/live_surge.py)."""
    O['age'] = O.groupby('obj').cumcount()
    O['g_r2'] = (O.glm_1m + np.nan_to_num(shifted(O, 'glm_1m', -1))) / 2
    r2_2 = shifted(O, 'g_r2', -2)
    O['g_dfrdt'] = O.g_r2 - np.nan_to_num(r2_2)
    D = np.column_stack([shifted(O, 'g_dfrdt', -k) for k in range(3, 13)])
    O['g_sigma'] = np.nanstd(D, axis=1)
    O['g_z_floor'] = O.g_dfrdt / np.maximum(np.nan_to_num(O.g_sigma), 0.1 * O.g_r2.clip(lower=1))
    mx = np.nanmax(np.column_stack([shifted(O, 'g_r2', -k) for k in range(2, 12)]), axis=1)
    O['g_rise10'] = np.log1p(O.g_r2) - np.log1p(np.nan_to_num(mx))
    O['g_rise4'] = np.log1p(O.g_r2) - np.log1p(shifted(O, 'g_r2', -4))
    # merge proxy: object ends, another object within 20 km at the next minute -> nearest one absorbed it
    O['g10_prev'] = shifted(O, 'glm_10m', -1)
    last = O.groupby('obj').tail(1)
    byt = {t: g for t, g in O[['obj', 'time_ns', 'cx', 'cy', 'glm_10m', 'g10_prev']].groupby('time_ns')}
    absorbed, merged_at = set(), set()
    for ob, t, x, y, n in zip(last.obj, last.time_ns, last.cx, last.cy, last.glm_10m):
        g = byt.get(t + MIN)
        if g is None or n < 3:                         # fading fragments (< 3 GLM flashes in 10 min) do not count
            continue
        d = np.hypot(g.cx.to_numpy() - x, g.cy.to_numpy() - y)
        gain = g.glm_10m.to_numpy() - np.nan_to_num(g.g10_prev.to_numpy())
        hit = (d <= 20) & (gain >= 0.5 * n)            # the neighbour's 10-min window takes over its flashes
        if hit.any():
            k = np.flatnonzero(hit)[d[hit].argmin()]
            absorbed.add(ob); merged_at.add((int(g.obj.to_numpy()[k]), t + MIN))
    O['merged'] = [(o, t) in merged_at for o, t in zip(O.obj, O.time_ns)]
    O['absorbed_obj'] = O.obj.isin(absorbed)
    return O


def build(site):
    O = pd.read_parquet(DIRS[site] / 'objects.parquet').sort_values(['obj', 'time_ns']).reset_index(drop=True)
    T = pd.read_parquet(DIRS[site] / 'minutes.parquet', columns=['time', 'lma', 'cv_group'])
    O['cv_group'] = site[:3] + '_' + O.cv_group.astype(str)
    O['lma'] = O.lma.fillna(0)
    O = object_feats(O)
    O['past'] = wsum(O, 'lma', -9, 0) / 10
    O['fut'] = wsum(O, 'lma', 1, 10) / 10
    absorbed = set(O.obj[O.absorbed_obj])
    mg = wsum(O.assign(mf=O.merged.astype(float)), 'mf', -9, 10) > 0
    end = O.groupby('obj').time_ns.transform('max')
    ends_soon = O.obj.isin(absorbed) & (end > O.time_ns) & (end <= O.time_ns + 10 * MIN)
    O['eligible'] = (O.age >= 9) & (O.glm_10m >= 3) & ~mg & ~ends_soon
    O['y'] = (O.fut >= RATIO * O.past) & (O.fut >= MIN_RATE)
    O['z'] = np.log((O.fut + 1) / (O.past + 1)); O['ly'] = np.log1p(O.fut)
    O['site'] = float(site == 'houston')
    g = sorted(T.cv_group.astype(str).unique()); fmap = {site[:3] + '_' + k: i % NFOLD for i, k in enumerate(g)}
    O['fold'] = O.cv_group.map(fmap)
    E = O[O.eligible].sort_values(['obj', 'time_ns']).reset_index(drop=True)
    H = float((T.lma >= 10).sum() / 60)            # active hours: regional LMA rate >= 10/min
    return E, H


def episodes(E):
    y = E.y.to_numpy(); seg = E.obj.to_numpy(); t = E.time_ns.to_numpy(); rows, i = [], 0
    while i < len(E):
        if y[i]:
            j = i
            while j + 1 < len(E) and y[j + 1] and seg[j + 1] == seg[i] and t[j + 1] - t[j] == MIN:
                j += 1
            rows.append((seg[i], t[i], t[j])); i = j + 1
        else:
            i += 1
    return pd.DataFrame(rows, columns=['seg', 'start', 'end'])


def warned_at(E, p, H, budget=1.0):
    """best share of episodes warned with <= budget wrong alerts per active hour (alert: upward crossing, 10-min
    cooldown; right: a surge minute within +-5 min; warned: an alert in [onset - 5, end])"""
    seg, t, y = E.obj.to_numpy(), E.time_ns.to_numpy(), E.y.to_numpy()
    ys = pd.Series(True, index=pd.MultiIndex.from_arrays([seg[y], t[y]]))
    near = np.zeros(len(E), bool)
    for k in range(-5, 6):
        near |= ys.reindex(pd.MultiIndex.from_arrays([seg, t + k * MIN])).notna().to_numpy()
    EP = episodes(E); eps = {s: (g.start.to_numpy(), g.end.to_numpy()) for s, g in EP.groupby('seg')}
    best = 0.0
    for thr in THRS:
        on = p >= thr
        prev = np.r_[False, on[:-1]] & (np.r_[-1, seg[:-1]] == seg) & (t - np.r_[0, t[:-1]] == MIN)
        keep, lastt = [], {}
        for i in np.flatnonzero(on & ~prev):
            if seg[i] in lastt and t[i] - lastt[seg[i]] < 10 * MIN:
                continue
            keep.append(i); lastt[seg[i]] = t[i]
        keep = np.array(keep, int)
        if (~near[keep]).sum() / H > budget:
            continue
        n = 0
        sk, tk = seg[keep], t[keep]
        for s, (st, en) in eps.items():
            ts = tk[sk == s]
            n += sum(bool(((ts >= a - 5 * MIN) & (ts <= b)).any()) for a, b in zip(st, en))
        best = max(best, n / max(1, len(EP)))
    return best, len(EP)


def fit(Etr, feats):
    X = Etr[feats]
    return (lgb.LGBMClassifier(**GBC, random_state=0).fit(X, Etr.y),
            lgb.LGBMRegressor(**GBR, random_state=0).fit(X, Etr.z),
            lgb.LGBMRegressor(**GBR, random_state=0).fit(X, Etr.ly))


def pred(models, E, feats):
    c, r, n = models
    return c.predict_proba(E[feats])[:, 1], r.predict(E[feats]), n.predict(E[feats])


def scores(E, P, H):
    p, rz, rn = P; big = (E.glm_10m >= 20).to_numpy()
    w, nep = warned_at(E, p, H)
    ez, en = rz - E.z.to_numpy(), rn - E.ly.to_numpy()
    return dict(auc=roc_auc_score(E.y, p), auc_big=roc_auc_score(E.y[big], p[big]), ap=average_precision_score(E.y, p),
                warned_1fa=w, episodes=nep, rise_r2=1 - np.mean(ez ** 2) / np.var(E.z),
                nowcast_err=float(np.exp(np.mean(np.abs(en)))), nowcast_r2=1 - np.mean(en ** 2) / np.var(E.ly))


def boot(E, a, b, n=500, seed=0):
    """storm-bootstrap of (score of b - score of a) for AUC, rise R2 and nowcast error factor"""
    g = E.cv_group.to_numpy(); groups = np.unique(g); idx = {k: np.flatnonzero(g == k) for k in groups}
    rng = np.random.default_rng(seed); out = {'auc': [], 'rise_r2': [], 'nowcast_err': []}
    y, z, ly = E.y.to_numpy(), E.z.to_numpy(), E.ly.to_numpy()
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        if y[ii].all() or not y[ii].any():
            continue
        out['auc'].append(roc_auc_score(y[ii], b[0][ii]) - roc_auc_score(y[ii], a[0][ii]))
        v = np.var(z[ii]); out['rise_r2'].append((np.mean((a[1][ii] - z[ii]) ** 2) - np.mean((b[1][ii] - z[ii]) ** 2)) / v)
        out['nowcast_err'].append(np.exp(np.mean(np.abs(b[2][ii] - ly[ii]))) - np.exp(np.mean(np.abs(a[2][ii] - ly[ii]))))
    return {k: [round(float(np.mean(v)), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
            for k, v in out.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = {s: build(s) for s in DIRS}
    res = {'definition': f'{RATIO:g}x, >= {MIN_RATE:g} flashes/min (strict LMA rule)', 'sites': {}, 'scores': {}, 'pooled_minus_within': {}}
    for s, (E, H) in S.items():
        res['sites'][s] = dict(object_minutes=len(E), surge_share=round(float(E.y.mean()), 4), episodes=len(episodes(E)),
                               active_hours=round(H, 1), storm_groups=int(E.cv_group.nunique()))
    print(json.dumps(res['sites'], indent=1), flush=True)
    fs = FEATS + ['site']
    for s, (E, H) in S.items():
        x = [k for k in S if k != s][0]; EX = S[x][0]
        P = {k: [np.full(len(E), np.nan) for _ in range(3)] for k in ('within', 'pooled', 'pooled_site')}
        for f in range(NFOLD):
            tr, va = (E.fold != f).to_numpy(), (E.fold == f).to_numpy()
            Ep = pd.concat([EX, E[tr]], ignore_index=True)
            for k, Etr, ff in (('within', E[tr], FEATS), ('pooled', Ep, FEATS), ('pooled_site', Ep, fs)):
                for j, v in enumerate(pred(fit(Etr, ff), E[va], ff)):
                    P[k][j][va] = v
        P['transfer'] = list(pred(fit(EX, FEATS), E, FEATS))
        res['scores'][s] = {k: {m: round(float(v), 3) if isinstance(v, float) else v for m, v in scores(E, p, H).items()} for k, p in P.items()}
        for k in ('pooled', 'pooled_site', 'transfer'):
            res['pooled_minus_within'][f'{s}|{k}'] = boot(E, P['within'], P[k])
        pd.DataFrame({'obj': E.obj, 'time_ns': E.time_ns, 'cv_group': E.cv_group, 'y': E.y, 'z': E.z, 'fut': E.fut, 'past': E.past,
                      **{f'{k}_{m}': P[k][j] for k in P for j, m in enumerate(('p', 'rise', 'now'))}}).to_parquet(OUT / f'oof_{s}.parquet')
        print(f'\n== target {s} (other site {x}): {len(E)} object-minutes, {res["sites"][s]["episodes"]} surge episodes', flush=True)
        print(f'  {"training":12s} {"AUC":>6s} {"AUC big":>8s} {"AP":>6s} {"warned@1/h":>10s} {"rise R2":>8s} {"nowcast x":>9s} {"now R2":>7s}   vs within: AUC / rise R2 / nowcast x [95% CI]')
        for k, r in res['scores'][s].items():
            b = res['pooled_minus_within'].get(f'{s}|{k}')
            bs = '' if b is None else '   ' + ' | '.join(f'{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]' for v in b.values())
            print(f"  {k:12s} {r['auc']:6.3f} {r['auc_big']:8.3f} {r['ap']:6.3f} {r['warned_1fa']:10.2f} {r['rise_r2']:8.3f} "
                  f"{r['nowcast_err']:9.3f} {r['nowcast_r2']:7.3f}{bs}", flush=True)
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

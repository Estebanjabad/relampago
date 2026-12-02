"""Train the live surge model: RELAMPAGO, thesis LMA rule (>= 5 sources), pipeline tables, pipeline features.

Surge (as models/jumps/surge.py): an object's mean LMA rate over the next 10 min is >= 2x its last-10-min mean and
>= 10 flashes/min. Rows, features and eligibility as models/houston/surge_sites.py (pipeline object features without
the LMA-network inputs, GLM rate-trend statistics, age; merge proxy).
  1. 5-fold storm-group CV -> out-of-fold probabilities
  2. isotonic calibration fitted on the out-of-fold probabilities
  3. alert threshold: the calibrated probability that warns the most surge episodes with <= BUDGET wrong alerts per
     active hour on the out-of-fold curve (alert = upward crossing, 10-min cooldown per object)
  4. final classifier on all eligible rows
Output models/live/surge_model.joblib (clf, calib, thr, feats, definition, cv scores) and models/live/train_summary.json.
Run: python -E -P models/live/train_surge.py [tables_dir]   (default ~/relampago_thesis_work/tables/train)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'models' / 'houston'))
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import surge_sites as SS

HERE = Path(__file__).resolve().parent
TABLES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'relampago_thesis_work' / 'tables' / 'train'
BUDGET = 1.0                      # wrong alerts per active hour


def alerts(seg, t, p, thr, MIN=SS.MIN):
    on = p >= thr
    prev = np.r_[False, on[:-1]] & (np.r_[-1, seg[:-1]] == seg) & (t - np.r_[0, t[:-1]] == MIN)
    keep, lastt = [], {}
    for i in np.flatnonzero(on & ~prev):
        if seg[i] in lastt and t[i] - lastt[seg[i]] < 10 * MIN:
            continue
        keep.append(i); lastt[seg[i]] = t[i]
    return np.array(keep, int)


def curve(E, p, H):
    """(thr, wrong alerts per active hour, share of episodes warned, median lead in min) for every threshold"""
    MIN = SS.MIN
    seg, t, y = E.obj.to_numpy(), E.time_ns.to_numpy(), E.y.to_numpy()
    ys = pd.Series(True, index=pd.MultiIndex.from_arrays([seg[y], t[y]]))
    near = np.zeros(len(E), bool)
    for k in range(-5, 6):
        near |= ys.reindex(pd.MultiIndex.from_arrays([seg, t + k * MIN])).notna().to_numpy()
    EP = SS.episodes(E); eps = {s: (g.start.to_numpy(), g.end.to_numpy()) for s, g in EP.groupby('seg')}
    rows = []
    for thr in SS.THRS:
        keep = alerts(seg, t, p, thr)
        sk, tk = seg[keep], t[keep]; n, leads = 0, []
        for s, (st, en) in eps.items():
            ts = tk[sk == s]
            for a, b in zip(st, en):
                hit = ts[(ts >= a - 5 * MIN) & (ts <= b)]
                if len(hit):
                    n += 1; leads.append((a - hit.min()) / MIN)
        rows.append((thr, (~near[keep]).sum() / H, n / max(1, len(EP)), float(np.median(leads)) if leads else np.nan, len(keep)))
    return pd.DataFrame(rows, columns=['thr', 'wrong_per_h', 'warned', 'lead_median', 'alerts']), len(EP)


def main():
    SS.DIRS['relampago'] = TABLES
    E, H = SS.build('relampago')
    feats = SS.FEATS
    print(f'{len(E)} eligible object-minutes, surge share {E.y.mean():.3f}, {len(SS.episodes(E))} episodes, '
          f'{H:.0f} active hours, {E.cv_group.nunique()} storm groups', flush=True)
    oof = np.full(len(E), np.nan)
    for f in range(SS.NFOLD):
        tr, va = (E.fold != f).to_numpy(), (E.fold == f).to_numpy()
        oof[va] = lgb.LGBMClassifier(**SS.GBC, random_state=0).fit(E.loc[tr, feats], E.y[tr]).predict_proba(E.loc[va, feats])[:, 1]
    calib = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(oof, E.y)
    pc = calib.predict(oof)
    cur, nep = curve(E, pc, H)
    ok = cur[cur.wrong_per_h <= BUDGET]
    best = ok.sort_values(['warned', 'thr'], ascending=[False, True]).iloc[0]
    big = (E.glm_10m >= 20).to_numpy()
    rel = pd.DataFrame({'p': pc, 'y': E.y}).assign(b=lambda d: pd.cut(d.p, [0, .02, .05, .1, .2, .3, .5, 1], include_lowest=True))
    summary = dict(definition=f'{SS.RATIO:g}x and >= {SS.MIN_RATE:g} LMA flashes/min over the next 10 min (thesis LMA rule)',
                   tables=str(TABLES), object_minutes=len(E), episodes=nep, active_hours=round(H, 1),
                   cv=dict(auc=round(roc_auc_score(E.y, oof), 3), auc_big=round(roc_auc_score(E.y[big], oof[big]), 3),
                           ap=round(average_precision_score(E.y, oof), 3),
                           brier_skill=round(1 - np.mean((pc - E.y) ** 2) / np.var(E.y), 3)),
                   alert=dict(threshold=float(best.thr), wrong_per_active_hour=round(float(best.wrong_per_h), 2),
                              surges_warned=round(float(best.warned), 3), lead_median_min=best.lead_median,
                              note='threshold picked on the same out-of-fold curve it is scored on: slightly optimistic'),
                   reliability=rel.groupby('b', observed=True).agg(n=('y', 'size'), forecast=('p', 'mean'), observed=('y', 'mean')).round(3).reset_index().astype({'b': str}).to_dict('records'))
    clf = lgb.LGBMClassifier(**SS.GBC, random_state=0).fit(E[feats], E.y)
    joblib.dump(dict(clf=clf, calib=calib, thr=float(best.thr), feats=feats, ratio=SS.RATIO, min_rate=SS.MIN_RATE,
                     summary=summary), HERE / 'surge_model.joblib')
    (HERE / 'train_summary.json').write_text(json.dumps(summary, indent=1, default=float))
    pd.DataFrame({'obj': E.obj, 'time_ns': E.time_ns, 'cv_group': E.cv_group, 'y': E.y, 'p_oof': pc}).to_parquet(HERE / 'oof.parquet')
    print(json.dumps(summary, indent=1, default=float))


if __name__ == '__main__':
    main()

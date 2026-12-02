"""Step 2: direct lightning-jump detection model (LightGBM classifier per GLM object-minute), nested storm CV.

Row = one 6-km GLM object at one minute (models/cache/jumps/glm_objects.parquet + objects.parquet features).
Label = an LMA truth jump (given definition) within 15 km of the object and +-2 min.
Score -> alerts: minutes with score > threshold are candidates; the same 6-min grouping and merge suppression as the
rule detectors turn them into alerts, scored with detect.match_alerts.

Inputs (all causal, data up to the end of minute t):
  - object features of the final model (GLM rate/history, flash size/energy, L2 detail, ABI footprint, geometry)
  - jump-rule statistics of the object's GLM rate: r2, dfrdt, sigma, z, rise vs the last 10 min
  - the same statistics of the estimator's predicted LMA rate (variant 'clf'; omitted in 'clf_nopred')
  - LMA network: listed station count (truth sensitivity)
Nested CV: 5 outer storm folds (outer_folds.csv). For outer fold k the estimator's rate comes from
models/preds/abl_jnest<k>_obj.parquet: inner leave-one-group-out predictions for the training groups and a prediction
from all training groups for fold k, so no estimator in the inputs has seen fold k. Each fold's operating threshold
is chosen by an inner 4-fold CV on the training folds (budget FA_BUDGET false alerts per active hour).
Run: python -P models/jumps/classifier.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd

import jumps as J
import detect as D

CACHE = D.CACHE
PREDS = ROOT / 'models' / 'preds'
THRS = np.round(np.concatenate([np.arange(0.02, 0.1, 0.01), np.arange(0.1, 0.9, 0.025)]), 3)
FA_BUDGET = 1.0
GBM = dict(objective='binary', learning_rate=0.03, n_estimators=400, num_leaves=15, min_child_samples=100,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=32, verbosity=-1)
DROP = {'obj', 'time', 'time_ns', 'lma', 'cv_group', 'cx', 'cy', 'cell', 'n_1m', 'n_win', 'merged', 'new', 'seg',
        'hist_ok', 'merge_recent', 'abi_age_min', 'solar_zenith'}


def rule_feats(S, p):
    """jump-rule statistics of a rate series already passed through J.series_stats"""
    g = S.groupby('seg')
    out = pd.DataFrame(index=S.index)
    out[p + 'r2'] = S.r2
    out[p + 'dfrdt'] = S.dfrdt
    out[p + 'sigma'] = S.sigma
    out[p + 'z'] = S.dfrdt / (S.sigma + 0.5)
    out[p + 'z_floor'] = S.dfrdt / np.maximum(S.sigma, 0.1 * S.r2.clip(lower=1))
    mx = g.r2.transform(lambda s: s.shift(2).rolling(10, min_periods=1).max())
    out[p + 'rise10'] = np.log1p(S.r2) - np.log1p(mx)
    out[p + 'rise4'] = np.log1p(S.r2) - np.log1p(g.r2.shift(4))
    return out


def network():
    import lma_network as N
    t = pd.DataFrame({'time': pd.to_datetime(sorted(G0.time_ns.unique()), utc=True)})
    n = N.per_minute_header(t)
    return pd.Series(n.net_nst_1h.to_numpy(), index=t.time.astype('int64').to_numpy())


def labels(S, T):
    """1 where a truth jump lies within 15 km and +-2 min of the object minute"""
    y = np.zeros(len(S), bool)
    tns = S.time_ns.to_numpy() // J.MIN
    order = np.argsort(tns, kind='stable'); ts = tns[order]
    cx, cy = S.cx.to_numpy(), S.cy.to_numpy()
    for jt, jx, jy in zip(T.time_ns.to_numpy() // J.MIN, T.cx.to_numpy(), T.cy.to_numpy()):
        lo, hi = np.searchsorted(ts, jt - D.LEAD), np.searchsorted(ts, jt + D.LAG, side='right')   # alert minute in [jump-LEAD, jump+LAG]
        idx = order[lo:hi]
        y[idx[np.hypot(cx[idx] - jx, cy[idx] - jy) <= D.TOL_KM]] = True
    return y


def base_table():
    global G0
    G0 = D.glm_objects()
    O = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'objects.parquet')
    feats = [c for c in O.columns if c not in DROP and c not in G0.columns and pd.api.types.is_numeric_dtype(O[c])]
    S = D.prepare(G0, 'glm_1m')
    S = S.merge(O[['obj', 'time_ns'] + feats], left_on=['cell', 'time_ns'], right_on=['obj', 'time_ns'], how='left')
    S = pd.concat([S, rule_feats(S, 'g_')], axis=1)
    S['net_nst'] = network().reindex(S.time_ns.to_numpy()).to_numpy()
    S['age'] = S.groupby('seg').cumcount()
    return S, ['glm_1m'] + feats + [c for c in S.columns if c.startswith('g_')] + ['net_nst', 'age']


def add_pred(S, k):
    P = pd.read_parquet(PREDS / f'abl_jnest{k}_obj.parquet', columns=['time_ns', 'obj', 'pred'])
    s = S[['cell', 'time_ns', 'seg']].merge(P, left_on=['cell', 'time_ns'], right_on=['obj', 'time_ns'], how='left')
    assert s.pred.notna().all()
    st = J.series_stats(s.assign(rate=s.pred)[['cell', 'time_ns', 'rate']].copy(), rate_col='rate')
    st = st.set_index(['cell', 'time_ns']).reindex(pd.MultiIndex.from_frame(s[['cell', 'time_ns']]))
    st.index = S.index
    st['seg'] = S.seg.to_numpy()
    f = rule_feats(st, 'p_')
    f['p_pred'] = s.pred.to_numpy(); f['p_log_ratio'] = np.log((s.pred.to_numpy() + 1) / (S.glm_1m.to_numpy() + 0.25))
    return f


def fit_predict(Xtr, ytr, Xva):
    return lgb.LGBMClassifier(**GBM, random_state=0).fit(Xtr, ytr).predict_proba(Xva)[:, 1]


def alerts_from_score(S, score, thr):
    idx = J.jumps_from_candidates(S, pd.Series(score > thr, index=S.index), exclude=S.merge_recent)
    return S.loc[idx, ['cell', 'time_ns', 'cx', 'cy', 'cv_group']]


def curve(S, score, T, H, mask=None):
    rows = []
    for thr in THRS:
        A = alerts_from_score(S, score, thr)
        if mask is not None:
            A = A[mask[A.index]]
        rows.append(dict(thr=thr, **D.score(A, T, H)))
    return pd.DataFrame(rows)


def main():
    S, base = base_table()
    fold = pd.read_csv(CACHE / 'outer_folds.csv', dtype={'cv_group': str}).set_index('cv_group').fold
    S['fold'] = S.cv_group.map(fold).fillna(-1).astype(int)
    TJ = pd.read_parquet(CACHE / 'truth_jumps.parquet')
    TJ['fold'] = TJ.cv_group.map(fold).fillna(-1).astype(int)
    reg = pd.read_parquet(CACHE / 'region_lma.parquet')
    mt = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'minute_table.parquet', columns=['time', 'cv_group'])
    reg['fold'] = reg.time.map(mt.set_index('time').cv_group).map(fold).fillna(-1).astype(int)
    H_all = D.active_hours()
    print(f'rows {len(S)}, base features {len(base)}', flush=True)
    results, oof_all = [], {}
    THR_CHOSEN = {}
    for d in J.TRUTH_DEFS:
        T = TJ[TJ.definition == d]
        y = labels(S, T)
        print(f'\n== {d}: {len(T)} jumps, positive object-minutes {y.sum()} ({y.mean():.4f})', flush=True)
        for variant in ('clf', 'clf_nopred'):
            oof = np.full(len(S), np.nan); chosen = []
            for k in range(5):
                va = (S.fold == k).to_numpy(); tr = ~va & (S.fold >= 0).to_numpy()
                X = S[base].copy()
                if variant == 'clf':
                    X = pd.concat([X, add_pred(S, k)], axis=1)
                oof[va] = fit_predict(X[tr], y[tr], X[va])
                # inner CV on the training folds to choose this fold's threshold under the false-alert budget
                inner = np.full(len(S), np.nan)
                for j in [f for f in range(5) if f != k]:
                    iva = (S.fold == j).to_numpy(); itr = tr & ~iva
                    inner[iva] = fit_predict(X[itr], y[itr], X[iva])
                trm = tr
                Ttr = T[T.fold.isin([f for f in range(5) if f != k])]
                Htr = float(((reg.r2 >= 10) & reg.fold.isin([f for f in range(5) if f != k])).sum() / 60)
                c = curve(S, np.nan_to_num(inner, nan=-1), Ttr, Htr, mask=trm)
                ok = c[c.fa_per_h <= FA_BUDGET]
                thr = float(ok.sort_values(['pod', 'thr'], ascending=[False, False]).thr.iloc[0]) if len(ok) else float(THRS[-1])
                chosen.append(thr)
                print(f'   {variant} fold {k}: threshold {thr:.3f} (inner POD {ok.pod.max() if len(ok) else 0:.2f} at <= {FA_BUDGET} FA/h)', flush=True)
            oof_all[(d, variant)] = oof
            THR_CHOSEN[f'{variant}_{d}'] = chosen
            # operating point: each fold's own threshold
            A = pd.concat([alerts_from_score(S, oof, chosen[k]).pipe(lambda a: a[S.fold[a.index].to_numpy() == k]) for k in range(5)])
            op = D.score(A, T, H_all)
            print(f'   {variant} operating point: POD {op["pod"]:.2f}  FA/h {op["fa_per_h"]:.2f}  FAR {op["far"]:.2f}  CSI {op["csi"]:.2f}', flush=True)
            results.append(dict(definition=d, detector=variant, setting='operating', **op))
            cv = curve(S, np.nan_to_num(oof, nan=-1), T, H_all)
            for _, r in cv.iterrows():
                results.append(dict(definition=d, detector=variant, setting=f'thr={r.thr:.3f}', **r.drop('thr').to_dict()))
    R_ = pd.DataFrame(results)
    R_.to_csv(D.out('step2_results.csv'), index=False)
    O = S[['cell', 'time_ns', 'cv_group', 'fold']].copy()
    for (d, v), o in oof_all.items():
        O[f'{v}_{d}'] = o
    O.to_parquet(D.out('classifier_oof.parquet'))
    import json
    D.out('classifier_thresholds.json').write_text(json.dumps(THR_CHOSEN))
    print('saved step2_results.csv, classifier_oof.parquet')


if __name__ == '__main__':
    main()

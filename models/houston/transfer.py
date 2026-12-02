"""Transfer test RELAMPAGO <-> Houston for the flash-rate model, both sites built by the same pipeline with the same LMA
flash rule (>= 10 sources with reduced chi2 <= 1 and >= 6 stations; the Houston LMA release rule).

For each target site S (the other site X):
  within    5-fold storm-group CV on S only (the reference: what S can learn from itself)
  transfer  trained on all of X, applied to S unchanged (does the model carry over?)
  pooled    5-fold storm-group CV on S, every fold trained on all of X + the training folds of S (does X help S?)
  pooled_site  the same with the site (0 RELAMPAGO / 1 Houston) as an extra input of every model
  glm_k     baselines GLM x k, k = LMA/GLM of the training rows (within) and of X (transfer)
Model = relampago_final_model/relampago/model.py (train/predict: offset + plain LightGBM Tweedie, background, ABI / no-ABI).
Scores on S's minutes with an ABI scan (metrics.evaluate; log error = 10-min blocks with >= 10 LMA flashes/min),
storm-bootstrap CIs of pooled - within and transfer - within.
Folds: 5 groups of storm groups (sorted by date, round robin) per site; the same folds in within and pooled.
Output models/houston/transfer/{summary.json, preds_<site>.parquet}.
Run: python -E -P models/houston/transfer.py [houston_tables_dir] [relampago_tables_dir]
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'relampago_final_model'))
import numpy as np
import pandas as pd

from relampago import metrics as MET, model as M

OUT = Path(__file__).resolve().parent / 'transfer'
DIRS = {'houston': Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'houston_work' / 'tables' / 'train',
        'relampago': Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / 'relampago_p10_work' / 'tables' / 'train'}
NFOLD = 5


def load(site):
    d = DIRS[site]
    T = pd.read_parquet(d / 'minutes.parquet').reset_index(drop=True)
    O = pd.read_parquet(d / 'objects.parquet').reset_index(drop=True)
    st = pd.read_parquet(d / 'abi_scan_times.parquet').scan_time
    T['cv_group'] = site[:3] + '_' + T.cv_group.astype(str); O['cv_group'] = site[:3] + '_' + O.cv_group.astype(str)
    T['site'] = float(site == 'houston'); O['site'] = float(site == 'houston')
    g = sorted(T.cv_group.unique()); f = {k: i % NFOLD for i, k in enumerate(g)}
    T['fold'] = T.cv_group.map(f)
    return T, O, st


def subset(T, O, mask):
    """Rows of T in mask, with O re-pointed to the new row numbers."""
    idx = np.flatnonzero(mask); inv = np.full(len(T), -1); inv[idx] = np.arange(len(idx))
    Os = O[mask[O.trow.to_numpy()]].copy(); Os['trow'] = inv[Os.trow.to_numpy()]
    return T.iloc[idx].reset_index(drop=True), Os.reset_index(drop=True), idx


def concat(parts):
    Ts, Os, n = [], [], 0
    for T, O in parts:
        O = O.copy(); O['trow'] = O.trow.to_numpy() + n; n += len(T)
        Ts.append(T); Os.append(O)
    cols_t = sorted(set.intersection(*[set(t.columns) for t in Ts])); cols_o = sorted(set.intersection(*[set(o.columns) for o in Os]))
    return pd.concat([t[cols_t] for t in Ts], ignore_index=True), pd.concat([o[cols_o] for o in Os], ignore_index=True)


def fit_predict(Ttr, Otr, Tte, Ote, site_flag=False):
    if not site_flag:
        return M.predict(M.train(Ttr, Otr), Tte, Ote)[0]
    keep = (M.F_ABI, M.F_GLM, M.BG_FEATURES)          # add the site as an input of all three models, then restore
    M.F_ABI, M.F_GLM, M.BG_FEATURES = M.F_ABI + ['site'], M.F_GLM + ['site'], M.BG_FEATURES + ['site']
    try:
        return M.predict(M.train(Ttr, Otr), Tte, Ote)[0]
    finally:
        M.F_ABI, M.F_GLM, M.BG_FEATURES = keep


def score(T, pred, st):
    ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
    r = MET.evaluate(Tk, pred[ok], st)
    s, w = MET.storm_level_split(T, ok, pred)
    keep = ('logRMSE_10min_active', 'R2_15min', 'rise_corr_big', 'storm_total_abs_log_ratio_median', 'storm_total_ratio_IQR')
    out = {k: (round(float(r[k]), 3) if not isinstance(r[k], str) else r[k]) for k in keep if k in r}
    out.update(storm_level=round(s, 3), within_storm=round(w, 3),
               median_ratio_10min=round(float(np.median((MET.block_sums(Tk, pred[ok]).v + 1) / (MET.block_sums(Tk, Tk.lma).v + 1))), 3))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = {s: load(s) for s in DIRS}
    res = {'sites': {}, 'scores': {}, 'diff_vs_within': {}}
    for s, (T, O, st) in S.items():
        has = T.abi_age_min.notna()
        res['sites'][s] = dict(minutes=len(T), minutes_abi=int(has.sum()), object_minutes=len(O), storm_groups=int(T.cv_group.nunique()),
                               lma=int(T.lma.sum()), glm=int(T.glm.sum()), lma_per_glm=round(float(T.lma.sum() / T.glm.sum()), 2),
                               active_10min_blocks=int((MET.block_sums(T[has].reset_index(drop=True), T.lma[has]).v >= 100).sum()))
    print(json.dumps(res['sites'], indent=1), flush=True)
    for s, (T, O, st) in S.items():
        x = [k for k in S if k != s][0]; TX, OX, _ = S[x]
        t0 = time.time()
        P = {k: np.full(len(T), np.nan) for k in ('within', 'pooled', 'pooled_site', 'glm_k_within')}
        for f in range(NFOLD):
            tr = (T.fold != f).to_numpy()
            Ttr, Otr, _ = subset(T, O, tr); Tte, Ote, ite = subset(T, O, ~tr)
            P['within'][ite] = fit_predict(Ttr, Otr, Tte, Ote)
            Tp, Op = concat([(TX, OX), (Ttr, Otr)])
            P['pooled'][ite] = fit_predict(Tp, Op, Tte, Ote)
            P['pooled_site'][ite] = fit_predict(Tp, Op, Tte, Ote, site_flag=True)
            P['glm_k_within'][ite] = Ttr.lma.sum() / Ttr.glm.sum() * Tte.glm.to_numpy()
            print(f'  {s} fold {f} done ({time.time() - t0:.0f} s)', flush=True)
        P['transfer'] = fit_predict(TX, OX, T, O)
        P['glm_k_transfer'] = TX.lma.sum() / TX.glm.sum() * T.glm.to_numpy()
        res['scores'][s] = {k: score(T, v, st) for k, v in P.items()}
        ok = T.abi_age_min.notna().to_numpy(); Tk = T[ok].reset_index(drop=True)
        for k in ('pooled', 'pooled_site', 'transfer', 'glm_k_within'):
            d, ci, pneg = MET.storm_bootstrap(Tk, P['within'][ok], P[k][ok])
            res['diff_vs_within'][f'{s}|{k}'] = dict(d=round(d, 3), ci=[round(float(c), 3) for c in ci], p_better=round(pneg, 3))
        pd.DataFrame({'time': T.time, 'cv_group': T.cv_group, 'lma': T.lma, 'glm': T.glm, 'has_abi': T.abi_age_min.notna(),
                      **P}).to_parquet(OUT / f'preds_{s}.parquet', index=False)
        print(f'\n== target {s} (other site {x}), log error on 10-min blocks with >= 10 LMA flashes/min', flush=True)
        for k, r in res['scores'][s].items():
            dd = res['diff_vs_within'].get(f'{s}|{k}')
            extra = f"  vs within {dd['d']:+.3f} [{dd['ci'][0]:+.3f}, {dd['ci'][1]:+.3f}]" if dd else ''
            print(f"  {k:15s} log err {r['logRMSE_10min_active']:.3f} (storm {r['storm_level']:.3f} / within {r['within_storm']:.3f})"
                  f" | R2 15 min {r.get('R2_15min', np.nan):.3f} | median pred/true {r['median_ratio_10min']:.2f}{extra}", flush=True)
    (OUT / 'summary.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

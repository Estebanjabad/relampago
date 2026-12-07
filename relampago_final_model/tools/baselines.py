"""Is LightGBM the right model? The final model's recipe with other model families in place of LightGBM.

Everything except the storm-object regression is the final model's (final_model.py): same objects and target, same 50
(ABI) / 38 (GLM-only) features, same leave-one-storm-group-out folds, same LightGBM background model, same average of an
"offset" model (a correction to k x GLM rate) and a "plain" model (the count itself), same scores.
Families:
  linear  Poisson log-linear regression (a GLM): log(rate) = offset + w.x       (PyTorch, Poisson loss)
  mlp     neural network, 2 hidden layers (128, 64), ReLU: log(rate) = offset + net(x)  (PyTorch, Poisson loss)
  rf      random forest; offset variant: forest on y / offset weighted by the offset (each leaf then holds
          sum(y) / sum(offset), the Poisson estimate of the correction factor), plain variant on y
Inputs for linear/mlp: missing values -> training median + a missing-value flag per input with gaps; standardised.
linear/mlp stop training when the Poisson loss on held-out training storms (15% of the training groups) stops improving.
Run: python -E -P tools/baselines.py linear|mlp|rf     (from relampago_final_model/)
  -> predictions/baseline_<family>.parquet, predictions/baselines_<family>.json (scores + storm bootstrap vs final)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import final_model as FM  # noqa: E402  (data, features, folds, background parameters)
import metrics as MET  # noqa: E402

FAMILY = sys.argv[1] if len(sys.argv) > 1 else 'linear'
T, O = FM.T, FM.O


# ------------------------------------------------------------------------------------------------ families
def prep(Xtr, Xva):
    """median imputation + missing flags + standardisation, from the training rows only"""
    Xtr, Xva = Xtr.to_numpy(float), Xva.to_numpy(float)
    gaps = np.isnan(Xtr).any(0) | np.isnan(Xva).any(0)
    med = np.nanmedian(Xtr, 0); med = np.where(np.isnan(med), 0, med)
    out = []
    for X in (Xtr, Xva):
        miss = np.isnan(X[:, gaps]).astype(float)
        X = np.where(np.isnan(X), med, X)
        out.append(np.hstack([X, miss]))
    mu, sd = out[0].mean(0), out[0].std(0); sd[sd < 1e-9] = 1
    return [(X - mu) / sd for X in out]


def torch_fit_predict(Xtr, ytr, offtr, Xva, offva, groups_tr, hidden, seed=0):
    import torch
    torch.manual_seed(seed); torch.set_num_threads(16)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups_tr); hold = np.isin(groups_tr, rng.choice(ug, max(1, round(0.15 * len(ug))), replace=False))
    A, B = prep(Xtr, Xva)
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    Xf, yf, of = t(A[~hold]), t(ytr[~hold]), t(offtr[~hold]); Xh, yh, oh = t(A[hold]), t(ytr[hold]), t(offtr[hold])
    layers, d = [], A.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.ReLU()]; d = h
    head = torch.nn.Linear(d, 1)
    with torch.no_grad():                                 # start at the mean rate (plain) or at the offset (offset)
        head.weight.mul_(0.1); head.bias.fill_(float(np.log(max(ytr.mean(), 1e-6) / np.exp(offtr).mean())) if offtr.any() else float(np.log(max(ytr.mean(), 1e-6))))
    net = torch.nn.Sequential(*layers, head)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3 if hidden else 3e-3, weight_decay=1e-5)
    loss = torch.nn.PoissonNLLLoss(log_input=True, full=False)
    best, best_state, bad, n = np.inf, None, 0, len(yf)
    for ep in range(60):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, 2048):
            b = perm[i:i + 2048]
            opt.zero_grad(); l = loss(net(Xf[b]).squeeze(1) + of[b], yf[b]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            lh = float(loss(net(Xh).squeeze(1) + oh, yh))
        if lh < best - 1e-5:
            best, bad = lh, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        return np.exp(net(t(B)).squeeze(1).numpy().astype(float) + offva), ep + 1


def rf_fit_predict(Xtr, ytr, offtr, Xva, offva, use_offset):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=150, min_samples_leaf=50, max_features=0.33, max_samples=0.5, n_jobs=48,
                              random_state=0)
    if use_offset:
        e = np.exp(offtr); m.fit(Xtr, ytr / e, sample_weight=e)
        return np.exp(offva) * m.predict(Xva)
    m.fit(Xtr, ytr); return m.predict(Xva)


# ------------------------------------------------------------------------------------------------ the final recipe
def run(mask_T, of, use_offset, log):
    """final_model.run with the object regression swapped"""
    import lightgbm as lgb
    Tm = T[mask_T].reset_index(drop=True); rowmap = np.flatnonzero(mask_T)
    inv = np.full(len(T), -1); inv[rowmap] = np.arange(len(rowmap))
    Om = O[mask_T[O.trow]].reset_index(drop=True); Om['mrow'] = inv[Om.trow]; ym = Om.lma.to_numpy(float)
    grp = Tm.cv_group.to_numpy()[Om.mrow]
    po = np.zeros(len(Om)); pb = np.zeros(len(Tm)); eps = []
    for g, tr, va in MET.logo_splits(Tm):
        itr = np.zeros(len(Tm), bool); itr[tr] = True; iva = np.zeros(len(Tm), bool); iva[va] = True
        otr, ova = itr[Om.mrow], iva[Om.mrow]
        if ova.any():
            k = ym[otr].sum() / Om.glm_1m[otr].sum()
            off = np.log(k * (Om.glm_2m.to_numpy() / 2 + FM.EPS)) if use_offset else np.zeros(len(Om))
            if FAMILY == 'rf':
                po[ova] = rf_fit_predict(Om.loc[otr, of], ym[otr], off[otr], Om.loc[ova, of], off[ova], use_offset)
            else:
                po[ova], ne = torch_fit_predict(Om.loc[otr, of], ym[otr], off[otr], Om.loc[ova, of], off[ova], grp[otr],
                                                (128, 64) if FAMILY == 'mlp' else ())
                eps.append(ne)
        mb = lgb.LGBMRegressor(**FM.BGP, random_state=0).fit(Tm.loc[tr, FM.BG_FEATURES], Tm.lma_bg.iloc[tr])
        pb[va] = mb.predict(Tm.loc[va, FM.BG_FEATURES])
    if eps:
        log(f'  epochs per fold: median {int(np.median(eps))}, range {min(eps)}-{max(eps)}')
    out = np.full(len(T), np.nan); out[rowmap] = np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + pb
    return out


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    has = T.abi_age_min.notna().to_numpy(); allm = np.ones(len(T), bool)
    parts = {}
    for name, mask, feats in (('glm_only', allm, FM.F_GLM), ('with_abi', has, FM.F_ABI)):
        for off in (True, False):
            log(f'{FAMILY}: {name} {"offset" if off else "plain"} ...')
            parts[name, off] = run(mask, feats, off, log)
    pred = {v: np.where(has, parts['with_abi', v], parts['glm_only', v]) for v in (True, False)}
    pred['avg'] = (pred[True] + pred[False]) / 2
    pd.DataFrame({'time': T.time, 'pred': pred['avg'], 'pred_offset': pred[True], 'pred_plain': pred[False], 'has_abi': has}
                 ).to_parquet(HERE / 'predictions' / f'baseline_{FAMILY}.parquet')
    fin = pd.read_parquet(HERE / 'predictions' / 'final_predictions.parquet').pred.to_numpy()
    ok = has; Tk = T[ok].reset_index(drop=True)
    res = {}
    for lab, p in (('average', pred['avg']), ('offset', pred[True]), ('plain', pred[False]), ('final LightGBM', fin)):
        r = MET.evaluate(Tk, p[ok], lab); st, wi = MET.storm_level_split(T, ok, p)
        res[lab] = dict(log_error=round(r['logRMSE_10min_active'], 4), storm_level=round(st, 4), within_storm=round(wi, 4),
                        R2_15min=round(r['R2_15min'], 4), RMSE_15min=round(r['RMSE_15min'], 1),
                        rise_corr=round(r['rise_corr_big'], 4), storm_totals=round(r['storm_total_abs_log_ratio_median'], 4),
                        sum_ratio=round(r['sum_ratio'], 4))
        log(f"{FAMILY} {lab:15s} log error {r['logRMSE_10min_active']:.3f} (storm {st:.3f} / within {wi:.3f}) | "
            f"R2 15 min {r['R2_15min']:.3f} | RMSE 15 min {r['RMSE_15min']:.0f} | rise corr {r['rise_corr_big']:.3f} | "
            f"storm totals {r['storm_total_abs_log_ratio_median']:.3f} | sum ratio {r['sum_ratio']:.2f}")
    d, ci, frac = MET.storm_bootstrap(Tk, fin[ok], pred['avg'][ok])
    res['vs_final'] = dict(diff=round(d, 4), ci95=[round(float(ci[0]), 4), round(float(ci[1]), 4)], share_better=round(frac, 3))
    log(f'{FAMILY} minus final LightGBM, log error {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] (storm bootstrap; {FAMILY} better in {frac:.0%})')
    res['seconds'] = round(time.time() - t0)
    (HERE / 'predictions' / f'baselines_{FAMILY}.json').write_text(json.dumps(res, indent=1))
    log(f'done in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

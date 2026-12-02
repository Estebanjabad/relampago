"""Does radar show updraft growth BEFORE lightning jumps? (radar test, 2026-12-02)

Units: radar reference cells (radar_cells.py) with radar properties (radar_props.py) and per-minute LMA / GLM counts
(flashes under the cell at the nearest volume, radar_compare.radar_cell_of). Truth: radar-tracked LMA jumps rad2 (2 sigma)
and rad2s (lasting) from radar_compare.py.
1. Composites: for every rad2s jump, each quantity in 4-min lag bins from -40 to +20 min, as log change from its mean at
   -40..-28 min; median over jumps, scaled so the mean over 0..+12 min = 1 -> when does each quantity rise?
2. Prediction test at every volume: issue time t0 = volume mid-time + 4 min (the scan is complete); sample = a cell seen in
   this and the previous volume, LMA-active (>= 1 flash/min over t0-10..t0), no jump in t0-10..t0. Label = jump of the
   cell in (t0, t0+15 min]. Features (causal): GLM and LMA means over t0-5..t0 and t0-15..t0-5 and their log ratio; radar
   level now and change since the previous volume and the one before. LightGBM, 5-fold CV grouped by storm group;
   ROC AUC and average precision for GLM only, radar only, GLM + radar, LMA only (reference: the truth's own past),
   all. Single-feature AUCs too.
Outputs models/cache/jumps/radar/lead.json, lead_composite.png.
Run: python -P models/jumps/radar_lead.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import relampago_lib as R
import cluster_compare as CC
import grid_jumps as GJ
import radar_compare as RCmp

MIN = 60_000_000_000
OUT = RCmp.OUT
RAD = ['zdrcol_km3', 'kdpcol_km3', 'vol35_m10_km3', 'vol40_m10_km3', 'vol30_m40_km3', 'ice_mass_kg', 'top30_km', 'top40_km',
       'zmax_m10']
TOPS = ['top30_km', 'top40_km', 'zmax_m10']
ISSUE_MIN, HORIZON = 4, 15
# radar quantities that separate lasting jumps from matched controls 8-16 min ahead (radar_composite.py)
COMPACT = ['d1_ice_mass_kg', 'd1_top40_km', 'd1_zmax_m10', 'd2_ice_mass_kg', 'd2_top40_km', 'd2_zmax_m10', 'top40_km', 'zmax_m10']


def per_minute_counts(t_ns, rc):
    ok = rc >= 0
    return pd.DataFrame({'cell': rc[ok], 'time_ns': t_ns[ok] // MIN * MIN}).groupby(['cell', 'time_ns']).size()


def window_mean(cnt, cells, t0, a, b):
    """mean count per minute over [t0+a, t0+b) minutes (zeros where no flashes)."""
    tot = np.zeros(len(cells)); t0 = np.broadcast_to(np.asarray(t0, np.int64), len(cells))
    for k in range(a, b):
        tot += cnt.reindex(pd.MultiIndex.from_arrays([cells, t0 + k * MIN])).fillna(0).to_numpy()
    return tot / (b - a)


def main():
    P = pd.read_parquet(OUT / 'cell_props.parquet')
    for c in ('top30_km', 'top40_km'):
        P.loc[P[c] > 20, c] = np.nan
    P = P.sort_values(['cell', 'time_ns']).reset_index(drop=True)
    vt, labs, C = RCmp.volumes()
    CC.load()
    minutes = CC.DATA['minutes']; mv = GJ.storm_motion(minutes)
    lt, lx, ly = CC.DATA['lma']; gt, gx, gy = CC.DATA['glm']
    l_rc, _ = RCmp.radar_cell_of(lt, lx, ly, vt, labs, C, minutes, mv, 4)
    g_rc, _ = RCmp.radar_cell_of(gt, gx, gy, vt, labs, C, minutes, mv, 4)
    g_rc[np.hypot(gx, gy) > R.RADIUS_KM] = -9
    Lc, Gc = per_minute_counts(lt, l_rc), per_minute_counts(gt, g_rc)
    TR = {k: pd.read_parquet(OUT / f'truth_{k}.parquet') for k in ('rad2', 'rad2s')}
    out = {}

    # ---- 1. composites around lasting jumps (superseded by radar_composite.py; skipped with --pred-only)
    T = TR['rad2s'] if '--pred-only' not in sys.argv else TR['rad2s'].iloc[:0]
    lags = np.arange(-40, 24, 4)
    comp = {}
    Pc = P.set_index('cell')
    for name in ['LMA', 'GLM'] + RAD:
        curves = []
        for c, tj in zip(T.cell, T.time_ns):
            if name in ('LMA', 'GLM'):
                cnt = Lc if name == 'LMA' else Gc
                v = np.array([window_mean(cnt, np.array([c]), tj, int(l), int(l) + 4)[0] for l in lags])
            else:
                if c not in Pc.index:
                    continue
                pc = Pc.loc[[c]]
                dt = (pc.time_ns.to_numpy() - tj) / MIN
                v = np.array([np.nanmean(pc[name].to_numpy()[(dt >= l) & (dt < l + 4)]) if ((dt >= l) & (dt < l + 4)).any() else np.nan
                              for l in lags])
            f = (lambda u: u) if name in TOPS else np.log1p
            base = np.nanmean(f(v[lags < -28]))
            curves.append(f(v) - base)
        A = np.array(curves) if curves else np.full((1, len(lags)), np.nan)
        med = np.nanmedian(A, axis=0)
        scale = np.nanmean(med[(lags >= 0) & (lags <= 12)])
        comp[name] = {'median_change': np.round(med, 3).tolist(), 'scaled': np.round(med / scale, 2).tolist() if scale > 0 else None,
                      'n': int(np.isfinite(A).any(axis=1).sum())}
    out['composite_lags_min'] = lags.tolist(); out['composite'] = comp
    print('lags', lags.tolist())
    for k, v in comp.items():
        print(f'{k:15s} n={v["n"]:4d}', v['scaled'])

    # ---- 2. prediction test
    P['prev_t'] = P.groupby('cell').time_ns.shift(1)
    S = P[P.prev_t.notna() & (P.time_ns - P.prev_t <= 15 * MIN)].copy()
    S['t0'] = (S.time_ns // MIN + ISSUE_MIN) * MIN
    cells, t0 = S.cell.to_numpy(), S.t0.to_numpy()
    S['lma_10'] = window_mean(Lc, cells, t0, -10, 0)
    S = S[S.lma_10 >= 1].copy(); cells, t0 = S.cell.to_numpy(), S.t0.to_numpy()
    for src, cnt in (('lma', Lc), ('glm', Gc)):
        S[f'{src}_5'] = window_mean(cnt, cells, t0, -5, 0)
        S[f'{src}_15_5'] = window_mean(cnt, cells, t0, -15, -5)
        S[f'{src}_trend'] = np.log1p(S[f'{src}_5']) - np.log1p(S[f'{src}_15_5'])
    g = P.groupby('cell')
    for c in RAD:
        f = (lambda u: u) if c in TOPS else np.log1p
        P[f'd1_{c}'] = f(P[c]) - f(g[c].shift(1)); P[f'd2_{c}'] = f(P[c]) - f(g[c].shift(2))
    S = S.merge(P[['cell', 'time_ns'] + [f'd{k}_{c}' for k in (1, 2) for c in RAD]], on=['cell', 'time_ns'], how='left')
    S['area_km2'] = S.merge(C[['cell', 'time_ns', 'area_km2']], on=['cell', 'time_ns'], how='left').area_km2.to_numpy()
    S['d1_area'] = S.merge(P[['cell', 'time_ns']].assign(a=C.set_index(['cell', 'time_ns']).area_km2.reindex(
        pd.MultiIndex.from_arrays([P.cell, P.time_ns])).to_numpy()).assign(
        d=lambda d: np.log1p(d.a) - np.log1p(d.groupby('cell').a.shift(1)))[['cell', 'time_ns', 'd']],
        on=['cell', 'time_ns'], how='left').d.to_numpy()
    mt = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'minute_table.parquet', columns=['time', 'cv_group'])
    grp = mt.set_index(mt.time.astype('int64')).cv_group
    S['cv_group'] = grp.reindex(S.t0).to_numpy()
    S = S[S.cv_group.notna()].reset_index(drop=True)
    feats = {'glm': ['glm_5', 'glm_15_5', 'glm_trend'],
             'radar': RAD + [f'd{k}_{c}' for k in (1, 2) for c in RAD] + ['area_km2', 'd1_area'],
             'lma': ['lma_5', 'lma_15_5', 'lma_trend']}
    sets = {'GLM only': feats['glm'], 'radar only': feats['radar'], 'GLM + radar': feats['glm'] + feats['radar'],
            'LMA past only (reference)': feats['lma'], 'LMA past + radar': feats['lma'] + feats['radar'],
            'all': feats['glm'] + feats['radar'] + feats['lma'],
            'GLM + compact radar': feats['glm'] + COMPACT, 'compact radar only': COMPACT}
    gkf = GroupKFold(n_splits=5)
    out['prediction'] = {}
    for tname, T in TR.items():
        jt = T.groupby('cell').time_ns.apply(np.array).to_dict()
        def has_jump(c, a, b):
            v = jt.get(c)
            return v is not None and bool(((v > a) & (v <= b)).any())
        y = np.array([has_jump(c, t, t + HORIZON * MIN) for c, t in zip(S.cell, S.t0)])
        ongoing = np.array([has_jump(c, t - 10 * MIN, t) for c, t in zip(S.cell, S.t0)])
        D = S[~ongoing].reset_index(drop=True); yy = y[~ongoing]
        D.assign(y=yy).to_parquet(OUT / f'lead_samples_{tname}.parquet')     # reused by abi_lead.py
        res = {'samples': int(len(D)), 'positives': int(yy.sum()), 'base_rate': round(float(yy.mean()), 4),
               'storm_groups': int(D.cv_group.nunique())}
        single = {}
        for c in feats['glm'] + feats['radar'] + feats['lma']:
            x = D[c].to_numpy(float); ok = np.isfinite(x)
            if ok.sum() > 100 and yy[ok].any():
                single[c] = round(float(roc_auc_score(yy[ok], x[ok])), 3)
        res['single_auc'] = dict(sorted(single.items(), key=lambda kv: -abs(kv[1] - 0.5)))
        for sname, cols in sets.items():
            pred = np.zeros(len(D))
            for tr, te in gkf.split(D, yy, D.cv_group):
                m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
                m.fit(D.loc[tr, cols], yy[tr]); pred[te] = m.predict_proba(D.loc[te, cols])[:, 1]
            res[sname] = {'auc': round(float(roc_auc_score(yy, pred)), 3), 'ap': round(float(average_precision_score(yy, pred)), 3)}
        out['prediction'][tname] = res
        print(f'\n== {tname}: {res["samples"]} samples, {res["positives"]} with a jump in the next {HORIZON} min '
              f'(base rate {res["base_rate"]:.3f}), {res["storm_groups"]} storm groups')
        for sname in sets:
            print(f'  {sname:28s} ROC AUC {res[sname]["auc"]:.3f}  avg precision {res[sname]["ap"]:.3f}')
        print('  single-feature AUC (top 12):', dict(list(res['single_auc'].items())[:12]))
    (OUT / 'lead.json').write_text(json.dumps(out, indent=1, default=float))

    if '--pred-only' in sys.argv:
        return
    # figure
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    x = lags + 2
    for name, st in (('LMA', dict(color='k', lw=2.5)), ('GLM', dict(color='0.5', lw=2)), ('zdrcol_km3', {}), ('kdpcol_km3', {}),
                     ('vol35_m10_km3', {}), ('vol40_m10_km3', {}), ('top40_km', {}), ('ice_mass_kg', {})):
        sc = comp[name]['scaled']
        if sc:
            ax.plot(x, sc, marker='o', ms=3, label=name, **st)
    ax.axvline(0, color='r', ls=':'); ax.axhline(0, color='0.8'); ax.axhline(1, color='0.8')
    ax.set_xlabel('minutes from lasting lightning jump (radar-tracked cells)')
    ax.set_ylabel('median change from -40..-28 min, scaled (0..+12 min = 1)')
    ax.legend(fontsize=8, ncol=2); ax.set_ylim(-0.5, 1.8)
    plt.tight_layout(); plt.savefig(OUT / 'lead_composite.png', dpi=90)


if __name__ == '__main__':
    main()

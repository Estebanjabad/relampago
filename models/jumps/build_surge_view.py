"""Build storm_viewer/site/surges.json for the viewer's Surges tab (surge.py v2 results).

Summary: every surge definition run (models/cache/jumps/surge/r*_m*/summary.json) and the 1-min ABI comparison
(r2_m10_abi1). Per storm day (split at 12 UTC): every 6-km GLM object segment of the main definition (2x, >= 10/min)
with a surge episode or a LightGBM alert, per minute: object LMA and GLM flashes, calibrated out-of-fold surge
probability (LightGBM, GLM-trend logistic), surge-label minutes, alerts at the <= 1 wrong alert/h operating point
(threshold of the object's outer fold; hit = surge minute of the object within +-5 min).
Rise forecast (surge_rise.py, calibrated 10/50/90 % quantiles of the next-10-min / last-10-min LMA ratio) per minute too.
Run after surge.py and surge_rise.py:  python -P models/jumps/build_surge_view.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import detect as D

MIN = 60_000_000_000
SUR = D.CACHE / 'surge'
MAIN = 'r2_m10'
OUT = ROOT / 'storm_viewer' / 'site' / 'surges.json'


def summ(tag):
    p = SUR / tag / 'summary.json'
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    keep = lambda m: {k: m[k] for k in ('auc', 'ap', 'bss', 'reliability', 'op_1', 'op_2') if k in m}
    return {'tag': tag, **{k: s[k] for k in ('definition', 'samples', 'surge_minutes', 'base_rate', 'episodes', 'active_hours')},
            'models': {k: keep(v) for k, v in s['models'].items()}}


def notes(defs, abi):
    pc = lambda v: f'{round(100 * v)}%'
    m = defs[0]['models']; g, t, l = m['gbm_nopred'], m['glm_trend'], m['lma_past']
    auc_g = [d['models']['gbm_nopred']['auc'] for d in defs]; auc_t = [d['models']['glm_trend']['auc'] for d in defs]
    out = [f"<b>Surges can be forecast, exact jumps could not.</b> On storms it never saw, LightGBM ranks surge minutes with AUC {g['auc']:.2f} "
           f"(GLM trend {t['auc']:.2f}). At an honest operating point (threshold set on the training storms) it warns {pc(g['op_1']['pod'])} of surges "
           f"with {g['op_1']['wrong_per_h']:.1f} wrong alerts per active hour, and {pc(g['op_2']['pod'])} at {g['op_2']['wrong_per_h']:.1f}/h; "
           f"the GLM trend warns {pc(t['op_1']['pod'])} and {pc(t['op_2']['pod'])}.",
           f"<b>The warnings come early enough to matter.</b> LightGBM alerts a median {g['op_1']['lead_median']:.0f}–{g['op_2']['lead_median']:.0f} min "
           f"before the LMA rate actually reaches the surge level, {pc(g['op_1']['lead_ge5'])}–{pc(g['op_2']['lead_ge5'])} at least 5 min ahead. "
           f"Even the true LMA trend, which knows the real past rate, mostly confirms surges already under way (median "
           f"{l['op_1']['lead_median']:.0f} min, {pc(l['op_1']['lead_ge5'])} ≥ 5 min ahead): the satellite object features "
           f"(flash size and energy, cloud tops, object growth) carry the early signal.",
           f"<b>The probabilities can be read at face value up to about 30%.</b> After calibration a forecast of 15% is followed by a surge about "
           f"15% of the time; the rare forecasts above 40% are too confident (few object-minutes). Brier skill {g['bss']:.2f} vs climatology.",
           f"<b>Not tied to one definition.</b> For surges from 1.5× to 3× and from 5 to 20 flashes/min, LightGBM's AUC stays "
           f"{min(auc_g):.2f}–{max(auc_g):.2f} against {min(auc_t):.2f}–{max(auc_t):.2f} for the GLM trend. Stricter surges (3×, ≥ 20/min) are "
           f"rarer but warned earlier.",
           "<b>The flash-rate model's estimate adds nothing here</b> (first run: AUC 0.879 with it vs 0.877 without), so the surge forecaster uses "
           "only the object features."]
    if abi:
        a, b = abi['models']['gbm_extra'], abi['models']['gbm_nopred']
        out.append(f"<b>1-minute cloud-top cooling does not help.</b> Where a 1-min sector exists ({abi['episodes']} surges), adding it leaves AUC at "
                   f"{a['auc']:.2f} (vs {b['auc']:.2f}) and warns {pc(a['op_1']['pod'])} vs {pc(b['op_1']['pod'])} of surges; the cooling signal that "
                   "precedes jumps on average is already carried by the regular ABI and GLM features, or too weak per storm.")
    return out


def rise_notes(R):
    pc = lambda v: f'{round(100 * v)}%'
    P, C, U, B = R['point'], R['coverage'], R['surges'], R['by_forecast']
    g, t, l = P['all|LightGBM median'], P['all|GLM trend, linear'], P['all|LMA trend, linear (ref)']
    gb = P['big|LightGBM median']
    hi = [b for b in B if float(b['bin'].strip('(]').split(', ')[0]) >= 1.6]
    lo = [b for b in B if float(b['bin'].strip('(]').split(', ')[1]) <= 0.8]
    n_hi = sum(b['n'] for b in hi); dbl_hi = sum(b['n'] * b['share_ge2'] for b in hi) / max(1, n_hi)
    n_lo = sum(b['n'] for b in lo); dbl_lo = sum(b['n'] * b['share_ge2'] for b in lo) / max(1, n_lo)
    n_all = sum(b['n'] for b in B)
    auc = lambda r, k: U[f'{r}x|{k}']['auc_big']
    return [
        f"<b>It forecasts the change better than any simple trend, but only roughly.</b> R² {g['r2']:.2f} ({gb['r2']:.2f} on big objects) against "
        f"{t['r2']:.2f} for the GLM trend and {l['r2']:.2f} for the true LMA trend; the typical error is a factor of {np.exp(g['mae']):.2f}.",
        f"<b>The ranges can be trusted.</b> After calibration on the training storms the 80% range contains the real rise "
        f"{pc(C['calibrated|0.1-0.9']['all'])} of the time (uncalibrated it was too narrow, {pc(C['raw|0.1-0.9']['all'])}).",
        f"<b>It is cautious.</b> It forecasts a rise of 1.6× or more for only {n_hi} of {n_all:,} object-minutes; when it does, the rate really doubles "
        f"{pc(dbl_hi)} of the time. When it forecasts a fall (0.8× or less, {pc(n_lo / n_all)} of minutes) only {pc(dbl_lo)} double. Big rises are "
        "forecast as 'some rise, wide range' rather than as a big number.",
        f"<b>One rise model does the work of a separate classifier per surge size.</b> On big objects its AUC equals the dedicated yes/no classifiers "
        f"(1.5×: {auc('1.5', 'rise model P(>= r)'):.2f} vs {auc('1.5', 'dedicated classifier'):.2f}; 2×: {auc('2', 'rise model P(>= r)'):.2f} vs "
        f"{auc('2', 'dedicated classifier'):.2f}; 3×: {auc('3', 'rise model P(>= r)'):.2f} vs {auc('3', 'dedicated classifier'):.2f}), and the "
        "share of surges warned differs by no more than the noise of the threshold choice (about ±5 points). The classifier stays slightly better "
        "for small 1.5× surges on small objects.",
    ]


def clean(v):
    """NaN / inf -> None everywhere (browsers reject NaN in JSON)"""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def nowcast_notes(N):
    sc = N['scores']; g = lambda s, k: sc[f'{s}|{k}']
    a, b = g('all', 'nowcast'), g('all', 'est_persist'); ab, bb = g('big', 'nowcast'), g('big', 'est_persist')
    lp = g('all', 'lma_persist'); fr, fb = g('before a fall', 'nowcast'), g('before a fall', 'est_persist')
    rr, rb = g('before a rise', 'nowcast'), g('before a rise', 'est_persist'); xr = g('all', 'est_x_rise')
    cov = N['coverage']['0.1-0.9']
    return [
        f"<b>Forecasting the next 10 min beats assuming nothing changes.</b> The nowcast's typical error is a factor of {a['err_factor']:.2f}, against "
        f"{b['err_factor']:.2f} for the flash-rate estimate held constant (R² {a['r2']:.2f} vs {b['r2']:.2f}); on big objects the median error drops "
        f"from {bb['abs_err_flmin']:.1f} to {ab['abs_err_flmin']:.1f} flashes/min. It even beats holding the TRUE LMA rate constant (×{lp['err_factor']:.2f}).",
        f"<b>Most of the gain is in forecasting decay.</b> Storms tracked while active usually weaken over the next 10 min; holding the rate constant "
        f"over-forecasts by a median {b['ratio_median']:.2f}×, the nowcast is unbiased ({a['ratio_median']:.2f}×). Before a fall its error is "
        f"×{fr['err_factor']:.2f} against ×{fb['err_factor']:.2f}.",
        f"<b>Rises are still not anticipated.</b> In the 10 min before a rise (≥ 1.5× and ≥ 10/min) every forecaster, the nowcast included, gives about "
        f"half the real rate (nowcast {rr['ratio_median']:.2f}×, estimate held constant {rb['ratio_median']:.2f}×), and the 80% range contains the truth "
        f"only {round(100 * cov['rise'])}% of the time there (overall {round(100 * cov['all'])}%). The surge probability is the better warning for rises.",
        f"<b>The simple combination gets most of the way.</b> The flash-rate estimate times the rise forecast's median already reaches ×{xr['err_factor']:.2f} "
        f"(R² {xr['r2']:.2f}); the dedicated nowcast adds a little more ({a['err_factor']:.2f}, R² {a['r2']:.2f}) plus honest ranges.",
    ]


def main():
    defs = [summ(t) for t in ('r2_m10', 'r1.5_m10', 'r3_m10', 'r2_m5', 'r2_m20')]
    defs = [d for d in defs if d]
    abi = summ('r2_m10_abi1')
    main_s = json.loads((SUR / MAIN / 'summary.json').read_text())
    thr_fold = main_s['models']['gbm_nopred']['op_1']['thresholds']
    F = pd.read_parquet(SUR / MAIN / 'oof.parquet')
    fold = pd.read_csv(D.CACHE / 'outer_folds.csv', dtype={'cv_group': str}).set_index('cv_group').fold
    F['fold'] = F.cv_group.map(fold).astype(int)
    F = F.sort_values(['seg', 'time_ns']).reset_index(drop=True)
    RZ = pd.read_parquet(SUR / 'rise' / 'oof.parquet', columns=['seg', 'time_ns', 'z', 'c10', 'c50', 'c90'])
    F = F.merge(RZ, on=['seg', 'time_ns'], how='left')
    NC = pd.read_parquet(SUR / 'nowcast' / 'oof.parquet', columns=['seg', 'time_ns', 'n10', 'n50', 'n90', 'est10'])
    F = F.merge(NC, on=['seg', 'time_ns'], how='left')
    # hits: alert within +-5 min of a surge minute of the same segment
    ys = set(zip(F.seg[F.y], F.time_ns[F.y]))
    F['hit'] = [any((s, t + k * MIN) in ys for k in range(-5, 6)) for s, t in zip(F.seg, F.time_ns)]
    show = F.groupby('seg').agg(surge=('y', 'any'), alert=('alert_gbm_1fa', 'any'))
    show = show[show.surge | show.alert]
    O = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'objects.parquet', columns=['obj', 'time_ns', 'lma'])
    G = D.glm_objects()[['cell', 'time_ns', 'glm_1m']]
    Ol = O.set_index(['obj', 'time_ns']).lma; Gl = G.set_index(['cell', 'time_ns']).glm_1m
    day_of = lambda ns: pd.to_datetime(ns - 12 * 3600 * 10**9, utc=True).normalize()
    segs = []
    for s, g in F[F.seg.isin(show.index)].groupby('seg'):
        c = int(g.cell.iloc[0]); a = int(g.time_ns.min()) - 10 * MIN; b = int(g.time_ns.max()) + 10 * MIN
        tt = np.arange(a, b + MIN, MIN)
        idx = pd.MultiIndex.from_arrays([np.full(len(tt), c), tt])
        lma = Ol.reindex(idx).fillna(0).to_numpy(); glm = Gl.reindex(idx).to_numpy()
        pos = ((g.time_ns.to_numpy() - a) // MIN).astype(int)
        p = [None] * len(tt); q = [None] * len(tt); r10 = [None] * len(tt); r50 = [None] * len(tt); r90 = [None] * len(tt); ra = [None] * len(tt)
        for i, v, w in zip(pos, g.p_gbm_nopred, g.p_glm_trend):
            p[i] = round(float(v), 3); q[i] = round(float(w), 3)
        n10 = [None] * len(tt); n50 = [None] * len(tt); n90 = [None] * len(tt); fa = [None] * len(tt); ep = [None] * len(tt)
        for i, a1, a2, a3, a4, a5 in zip(pos, g.n10, g.n50, g.n90, g.fut, g.est10):
            if np.isfinite(a2):
                n10[i], n50[i], n90[i], fa[i], ep[i] = (round(float(v), 1) for v in (a1, a2, a3, a4, a5))
        for i, a1, a2, a3, a4 in zip(pos, g.c10, g.c50, g.c90, g.z):
            if np.isfinite(a2):
                r10[i], r50[i], r90[i], ra[i] = (round(float(np.exp(v)), 2) for v in (a1, a2, a3, a4))
        y = pos[g.y.to_numpy()]
        runs = []
        for i in y:
            if runs and i == runs[-1][1] + 1:
                runs[-1][1] = int(i)
            else:
                runs.append([int(i), int(i)])
        al = [[int(i), bool(h)] for i, h in zip(pos[g.alert_gbm_1fa.to_numpy()], g.hit[g.alert_gbm_1fa.to_numpy()])]
        segs.append(dict(day=day_of(a), a=a, id=c, dist=float(np.hypot(g.cx, g.cy).mean()), n=len(tt),
                         l=[int(v) for v in lma], g=[None if not np.isfinite(v) else int(v) for v in glm], p=p, q=q,
                         r10=r10, r50=r50, r90=r90, ra=ra, n10=n10, n50=n50, n90=n90, fa=fa, ep=ep,
                         y=runs, al=al, thr=thr_fold[int(g.fold.iloc[0])], peak=float(lma.max())))
    days = []
    for d in sorted({s['day'] for s in segs}):
        ss = sorted([s for s in segs if s['day'] == d], key=lambda s: s['a'])
        t0 = min(s['a'] for s in ss)
        objs = [{'id': s['id'], 'o': (s['a'] - t0) // MIN, 'dist': round(s['dist']), **{k: s[k] for k in ('l', 'g', 'p', 'q', 'r10', 'r50', 'r90', 'ra', 'n10', 'n50', 'n90', 'fa', 'ep', 'y', 'al', 'thr')}}
                for s in ss]
        days.append({'day': d.strftime('%Y-%m-%d'), 't0': pd.Timestamp(t0, tz='UTC').isoformat(), 'objs': objs,
                     'episodes': sum(len(o['y']) for o in objs), 'alerts': sum(len(o['al']) for o in objs),
                     'hits': sum(a[1] for o in objs for a in o['al'])})
    OUT.write_text(json.dumps(clean({'built': pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC'),
                               'defs': defs, 'abi': abi, 'notes': notes(defs, abi), 'rise': (RS := json.loads((SUR / 'rise' / 'summary.json').read_text())), 'rise_notes': rise_notes(RS),
                               'nowcast': (NS := json.loads((SUR / 'nowcast' / 'summary.json').read_text())), 'nowcast_notes': nowcast_notes(NS),
                               'days': days}), separators=(',', ':'), allow_nan=False))
    print(f'{OUT}: {len(days)} days, {len(segs)} object segments, {OUT.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()

"""Numbers for the thesis Findings view of the storm viewer -> storm_viewer/site/findings.json.

python -P models/findings/build_findings.py <final preds file in models/preds> <final iteration id>
All model scores use tag 'paper' (paper-only LMA dropouts), minutes with an ABI scan, the fixed metric set of
relampago_lib.evaluate. Sections whose numbers come from older runs say so in their 'source'.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'models'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lma_network as NW  # noqa: E402
import relampago_lib as R  # noqa: E402
from eval_network import decomp  # noqa: E402

P = ROOT / 'models' / 'preds'; ITER = ROOT / 'storm_viewer' / 'iterations'
FINAL_FILE, FINAL_ID = sys.argv[1], sys.argv[2]
T = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'minute_table.parquet').reset_index(drop=True)
OK = T.abi_age_min.notna().to_numpy(); TK = T[OK].reset_index(drop=True)
MIN = 60_000_000_000
r3 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 3)


def pred(f, col='combined'):
    return pd.read_parquet(P / f).set_index('time')[col].reindex(T.time).to_numpy()


def scores(p, label):
    r = R.evaluate(TK, p[OK], label)
    st, wi = (float(x) for x in decomp(T, OK, p).split(' / '))
    return {'model': label, 'log_error': r3(r['logRMSE_10min_active']), 'storm_level': st, 'within_storm': wi,
            'r2_15': r3(r['R2_15min']), 'rmse_15': r3(r['RMSE_15min']), 'rise_corr': r3(r['rise_corr_big']),
            'rise_captured': r3(r['rise_captured_median']), 'storm_total': r3(r['storm_total_abs_log_ratio_median']),
            'sum_ratio': r3(r['sum_ratio'])}


def boot(a, b):
    m, ci, f = R.storm_bootstrap(TK, a[OK], b[OK])
    return {'d': r3(m), 'lo': r3(ci[0]), 'hi': r3(ci[1]), 'share_better': r3(f)}


def glm_times_k():
    """Simplest baseline: LMA = k x GLM, k = LMA/GLM ratio of the training storms (leave-one-storm-out)."""
    p = np.full(len(T), np.nan)
    for g, tr, va in R.logo_splits(T):
        p[va] = T.lma.iloc[tr].sum() / T.glm.iloc[tr].sum() * T.glm.iloc[va].to_numpy()
    return p


# ---------------------------------------------------------------- 1. progress
MILESTONES = [('it0aF_gridded_reference', 'Gridded Tweedie (starting point)'), ('it1f_regional_offset', 'Regional, GLM offset'),
              ('it2f_objects_offset', 'Storm objects'), ('it7_l2', '+ GLM L2 detail'), ('it12_blend10', '+ NUEVO blend'),
              ('it14_added_days', '+ 5 missing storm days'), ('it16_network', '+ LMA network state'),
              ('it16c_network_abi_flash', 'Best blend (16c)'), ('it17a_it7_simple', 'Simplified (17a)'),
              (FINAL_ID, 'Final simple model')]


def progress():
    out = []
    for iid, label in MILESTONES:
        f = ITER / f'{iid}.json'
        if not f.exists():
            continue
        m = json.loads(f.read_text())['metrics']
        out.append({'id': iid, 'label': label, 'log_error': r3(m.get('logRMSE_10min_active')), 'r2_15': r3(m.get('R2_15min')),
                    'rise_corr': r3(m.get('rise_corr_big')), 'rmse_15': r3(m.get('RMSE_15min'))})
    return out


# ---------------------------------------------------------------- 2. final vs alternatives + ablation
def comparison():
    base = pred('it7_paper_xabi_net.parquet'); fin = pred(FINAL_FILE); gk = glm_times_k()
    it16c = pd.read_parquet(ITER / 'it16c_network_abi_flash.parquet').set_index('time').pred.reindex(T.time).to_numpy()
    it17b = pd.read_parquet(ITER / 'it17b_it7_nuevo20.parquet').set_index('time').pred.reindex(T.time).to_numpy()
    rows = [scores(gk, 'GLM x k (one ratio)'), scores(base, '17a storm-object model'), scores(fin, 'Final simple model')]
    both = OK & np.isfinite(it17b) & np.isfinite(it16c)
    rows.append(dict(scores(np.where(np.isfinite(it17b), it17b, base), '17b (+35% NUEVO-20km)'), note='blend'))
    rows.append(dict(scores(np.where(np.isfinite(it16c), it16c, base), '16c best blend (3 models)'), note='blend'))
    vs = {'final_vs_glmk': boot(gk, fin), 'final_vs_17a': boot(base, fin),
          'final_vs_16c': boot(fin, np.where(np.isfinite(it16c), it16c, fin))}
    abl = pd.read_csv(P / 'ablation_table.csv').replace({np.nan: None}).to_dict('records')
    return {'rows': rows, 'bootstrap': vs, 'ablation': abl, 'blend_minutes_note': int(both.sum())}


# ---------------------------------------------------------------- 4. what drives it (drop-a-group retrains)
def drivers():
    abl = pd.read_csv(P / 'ablation_table.csv').set_index('run')
    names = {'no_glm_rate': 'GLM rate + history', 'no_geometry': 'Geometry (distance, spread)', 'no_network': 'LMA network state',
             'no_size_energy': 'GLM flash size / energy', 'no_abi_c13': 'ABI 10.3 um cold tops', 'no_l2': 'GLM L2 detail',
             'no_extra_abi': 'Extra ABI channels', 'no_time': 'Time of day', 'no_regional': 'Regional context',
             'glm_only': 'All ABI (GLM-only model)'}
    out = [{'group': lab, 'd_log': r3(abl.loc[k, 'd log']), 'lo': r3(abl.loc[k, 'CI lo']), 'hi': r3(abl.loc[k, 'CI hi']),
            'd_rise': r3(abl.loc[k, 'rise corr'] - abl.loc['17a (reference)', 'rise corr'])}
           for k, lab in names.items() if k in abl.index]
    O = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'objects.parquet')
    O = O[O.time_ns.isin(T.time.astype('int64'))]
    O['d'] = pd.cut(O.min_dist, [0, 20, 40, 60, 80, 100, 115])
    k_dist = O.groupby('d', observed=True).apply(lambda g: g.lma.sum() / max(g.glm_1m.sum(), 1)).round(2)
    N = T.join(NW.per_minute(T)[['net_nst_day']])
    k_net = N.groupby('net_nst_day').apply(lambda g: pd.Series({'k': g.lma.sum() / g.glm.sum(), 'minutes': len(g)}))
    k_net = k_net[k_net.minutes >= 300]
    return {'groups': sorted(out, key=lambda r: -(r['d_log'] or 0)),
            'k_by_distance': [{'bin': str(i), 'k': float(v)} for i, v in k_dist.items()],
            'k_by_stations': [{'stations': int(i), 'k': round(float(r.k), 2), 'minutes': int(r.minutes)} for i, r in k_net.iterrows()]}


# ---------------------------------------------------------------- 5. LMA is not absolute truth
def lma_truth():
    L = pd.read_parquet(R.CLEAN / 'lma_clean.parquet'); G = pd.read_parquet(R.CLEAN / 'glm_clean.parquet')
    tset = set(T.time.astype('int64'))
    L = L[pd.to_datetime(L.time, utc=True).dt.floor('min').astype('int64').isin(tset) & (L.distance_km <= 100)]
    G = G[pd.to_datetime(G.time, utc=True).dt.floor('min').astype('int64').isin(tset) & (G.distance_km <= 100)]
    bins = [0, 20, 40, 60, 80, 100]
    L['ring'] = pd.cut(L.distance_km, bins); G['ring'] = pd.cut(G.distance_km, bins)
    L['size'] = pd.cut(L.area, [-1, 1, 5, 50, 1e9], labels=['< 1 km²', '1–5 km²', '5–50 km²', '≥ 50 km²'])
    tab = L.pivot_table(index='ring', columns='size', values='flash_id', aggfunc='count', observed=False)
    g = G.groupby('ring', observed=False).size()
    rows = []
    for ring in tab.index:
        r = {'ring': f'{int(ring.left)}–{int(ring.right)} km', 'all': round(float(tab.loc[ring].sum() / g[ring]), 2),
             'sources': float(L[L.ring == ring].n_points.median())}
        for s in tab.columns:
            r[str(s)] = round(float(tab.loc[ring, s] / g[ring]), 2)
        rows.append(r)
    big = {'source': 'models/eval_big_target.py (tag paper, 2026-11-25)', 'truth_spread_all': 0.486, 'truth_spread_big': 0.276,
           'model_all': {'total': 0.389, 'storm': 0.217, 'within': 0.323, 'floor': 0.054},
           'model_big': {'total': 0.401, 'storm': 0.225, 'within': 0.332, 'floor': 0.073},
           'storms_off_125': [9, 6], 'n_storms': 27}
    return {'range_size': rows, 'sizes': [str(s) for s in tab.columns], 'large_flash_test': big}


# ---------------------------------------------------------------- 6. GLM detection efficiency
def glm_de(fin):
    D = pd.read_parquet(ROOT / 'models' / 'phase0' / 'lma_detected.parquet')
    D = D[pd.to_datetime(D.time, utc=True) >= R.STUDY_START] if hasattr(R, 'STUDY_START') else D
    D['size'] = pd.cut(D.area, [-1, 1, 5, 20, 50, 1e9], labels=['< 1', '1–5', '5–20', '20–50', '≥ 50'])
    by = D.groupby('size', observed=False).det.agg(['mean', 'size'])
    S = pd.DataFrame({'storm': T.cv_group[OK], 'lma': T.lma[OK], 'p': fin[OK]}).groupby('storm').sum()
    S = S[S.lma >= 1000]; de = D.groupby('cv_group').det.mean()
    st = [{'storm': s, 'de': r3(de.get(s, np.nan)), 'ratio': r3(r.p / r.lma), 'lma': int(r.lma)} for s, r in S.iterrows()]
    return {'by_size': [{'size': str(i), 'de': r3(r['mean']), 'n': int(r['size'])} for i, r in by.iterrows()],
            'overall': r3(D.det.mean()), 'per_storm': st, 'source': 'models/phase0/flash_matching.py (25 km, ±0.5 s)'}


# ---------------------------------------------------------------- 7. dropouts: the documented 2019-01-25 case
def dropout_case():
    S = pd.read_parquet(ROOT / 'models' / 'cache' / 'lma_stations.parquet')
    S['start'] = pd.to_datetime(S.start, utc=True)
    S = S[(S.start >= '2019-01-25 18:00') & (S.start < '2019-01-26 00:00')].sort_values('start')
    H = S[[f'src_st{k}' for k in range(6, 12)]].to_numpy(float)
    S['share7'] = 1 - H[:, 0] / np.maximum(H.sum(1), 1)
    A = pd.read_parquet(ROOT / 'models' / 'cache' / 'added5' / 'minute_table.parquet')     # keeps the dropout minutes
    A = A[(A.time >= '2019-01-25 18:00') & (A.time < '2019-01-26 00:00')]
    b = A.groupby(A.time.dt.floor('10min'))[['lma', 'glm']].sum()
    paper = pd.read_csv(R.CLEAN / 'lma_unreliable_periods_paper.csv')
    for c in ('start', 'end'):
        paper[c] = pd.to_datetime(paper[c], utc=True, format='mixed')
    paper = paper[paper.reason.str.startswith('LMA station dropout', na=False)]
    rows = [{'t': t.strftime('%H:%M'), 'share7': r3(S.set_index('start').share7.get(t, np.nan)),
             'lma': int(b.lma.get(t, 0)), 'glm': int(b.glm.get(t, 0)),
             'dropout': bool(((paper.start <= t) & (paper.end > t)).any())} for t in b.index]
    return {'rows': rows, 'flagged_statistical': 75, 'flagged_to7': 52, 'flagged_to6': 5, 'flagged_8plus': 18,
            'paper': 'Lang et al. 2020, suppl. Fig. S1: network down to 6 stations ~20:00 and ~21:00 UTC (LMA board malfunction)'}


# ---------------------------------------------------------------- 8. where the error remains (per storm DAY)
SPLIT_H = 12      # a storm day starts 12 UTC (09 local); a CV storm group can hold several days (2019-01-08 holds 01-09)
ECHO = ROOT / 'models' / 'phase0' / 'echo_depth_volumes.parquet'    # from models/phase0/echo_depth_all.py
day_of = lambda t: (pd.to_datetime(t, utc=True) - pd.Timedelta(hours=SPLIT_H)).dt.strftime('%Y-%m-%d')


def echo_by_day():
    V = pd.read_parquet(ECHO)
    V['d'] = day_of(V.time)
    return V.groupby('d').apply(lambda x: pd.Series({c: np.average(x[c].fillna(x[c].mean()), weights=x.lma)
                                                     for c in ('depth', 'flash_alt', 'top30')}), include_groups=False)


def error_anatomy(fin):
    D = pd.read_parquet(ROOT / 'models' / 'phase0' / 'lma_detected.parquet')
    de = D.groupby(day_of(D.time)).det.mean()
    E = echo_by_day()
    S = pd.DataFrame({'day': day_of(T.time[OK]).to_numpy(), 'lma': T.lma[OK].to_numpy(), 'glm': T.glm[OK].to_numpy(),
                      'p': fin[OK]}).groupby('day').sum()
    S = S[S.lma >= 1000].assign(ratio=lambda d: d.p / d.lma, lma_glm=lambda d: d.lma / d.glm).sort_values('ratio')
    rows = [{'storm': s, 'lma': int(r.lma), 'ratio': r3(r.ratio), 'lma_glm': r3(r.lma_glm), 'de': r3(de.get(s, np.nan)),
             'depth': r3(E.depth.get(s, np.nan)), 'flash_alt': r3(E.flash_alt.get(s, np.nan)), 'top30': r3(E.top30.get(s, np.nan))}
            for s, r in S.iterrows()]
    st, wi = (float(x) for x in decomp(T, OK, fin).split(' / '))
    return {'storms': rows, 'storm_level': st, 'within_storm': wi, 'split_utc': SPLIT_H}


# ---------------------------------------------------------------- 8b. the 2019-01-08 case: flashes deep under the cloud top
def case_0108(fin):
    m = (T.time >= '2019-01-08 15:00') & (T.time < '2019-01-08 21:30')
    b = pd.DataFrame({'t': T.time[m].dt.floor('10min'), 'lma': T.lma[m], 'glm': T.glm[m], 'p': fin[m.to_numpy()]}).groupby('t').sum()
    V = pd.read_parquet(ECHO); V['d'] = day_of(V.time)
    v = V[(V.time >= '2019-01-08 16:00') & (V.time < '2019-01-08 21:30')].sort_values('time')
    w = (T.time >= '2019-01-08 16:00') & (T.time < '2019-01-08 19:30')
    S = V.groupby('d').apply(lambda x: pd.Series({'lma': x.lma.sum(), 'glm': x.glm.sum(), 'pred': x.pred.sum(),
                             **{c: np.average(x[c].fillna(x[c].mean()), weights=x.lma) for c in ('depth', 'flash_alt', 'top30', 'top40')}}),
                             include_groups=False)
    S = S[S.lma >= 500].assign(ratio=lambda d: d.pred / d.lma, lma_glm=lambda d: d.lma / d.glm)
    sp = lambda a, b_: r3(S[a].corr(np.log(S[b_]), method='spearman'))
    Dv = V.copy()
    for c in ('depth', 'top30', 'log_err'):
        Dv[c] = Dv[c] - Dv.groupby('d')[c].transform('mean')
    return {'blocks': [{'t': t.strftime('%H:%M'), 'lma': int(r.lma), 'glm': int(r.glm), 'p': round(float(r.p))} for t, r in b.iterrows()],
            'volumes': [{'t': t.strftime('%H:%M'), 'flash_alt': r3(r.flash_alt), 'top30': r3(r.top30)} for t, r in zip(v.time, v.itertuples())],
            'afternoon': {'ratio': r3(np.nansum(fin[w.to_numpy()]) / T.lma[w].sum()), 'lma_glm': r3(T.lma[w].sum() / T.glm[w].sum()),
                          'lma': int(T.lma[w].sum())},
            'days': [{'day': d, 'ratio': r3(r.ratio), 'depth': r3(r.depth), 'flash_alt': r3(r.flash_alt), 'top30': r3(r.top30),
                      'lma_glm': r3(r.lma_glm), 'lma': int(r.lma)} for d, r in S.iterrows()],
            'corr': {'depth_err': sp('depth', 'ratio'), 'top30_err': sp('top30', 'ratio'), 'top40_err': sp('top40', 'ratio'),
                     'flash_alt_err': sp('flash_alt', 'ratio'), 'depth_lmaglm': sp('depth', 'lma_glm'),
                     'top30_flash_alt': r3(S.top30.corr(S.flash_alt, method='spearman')),
                     'within_depth_err': r3(Dv.depth.corr(Dv.log_err, method='spearman')),
                     'within_top30_err': r3(Dv.top30.corr(Dv.log_err, method='spearman'))},
            'n_days': int(len(S)), 'n_volumes': int(len(V)), 'source': 'models/phase0/echo_depth_all.py (RMA1 30-dBZ top, LMA ctr_alt)'}


# ---------------------------------------------------------------- 9. what did not help (as measured)
NEGATIVE = [
    ('November 2018 data', '+0.025 (all Nov); −0.002 n.s. without 11-10/11', 'added5/nov tags',
     'Network still being installed; one storm predicted 2.4x too high.'),
    ('ERA5 environment as features (it10)', 'no CV gain', 'drop-era', 'Shear correlates with storm error (+0.44) but 25 storms are too few to learn it.'),
    ('Warm-top calibration (it9)', '+0.002 n.s.', 'it8 data', 'The model already uses ABI cold-top measures.'),
    ('Two-component (large + small flashes)', 'no gain in an oracle test', 'phase 0', 'Predicting the parts separately adds nothing over the total.'),
    ('Block-level stacker on 17a', '+0.025 (worse)', 'drop', 'Over-fits the 10-min structure.'),
    ('Flash-level model alone (it15)', '0.425 vs 0.421; R² 0.78', 'added5', 'Good storm level, poor 15-min accuracy; only useful in a blend.'),
    ('Training without statistically flagged dropouts', '+0.005 n.s.', 'drop', '1% of minutes; only paper-documented dropouts are now excluded.'),
    ('RMA1 radar features (it18)', '−0.027 [−0.076, +0.003]; −0.004 without 12-11', 'paper/drop', '82% of the gain is one small storm.'),
    ('Radar-only model (it19a)', '0.780 vs 0.390', 'drop', 'GLM-dim storms look ordinary to the radar too.'),
    ('Large-flash truth (≥ 5 km²)', '0.401 vs 0.389 on the same blocks', 'paper', 'Truth is more consistent, model error unchanged.'),
]


def main():
    fin = pred(FINAL_FILE)
    out = {'built': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'final_id': FINAL_ID,
           'data': {'minutes': int(len(T)), 'minutes_abi': int(OK.sum()), 'storm_groups': int(T.cv_group.nunique()),
                    'lma_flashes': int(T.lma.sum()), 'glm_flashes': int(T.glm.sum())},
           'progress': progress(), 'comparison': comparison(), 'drivers': drivers(), 'lma_truth': lma_truth(),
           'glm_de': glm_de(fin), 'dropouts': dropout_case(), 'errors': error_anatomy(fin), 'case_0108': case_0108(fin),
           'negative': [dict(zip(('what', 'result', 'data', 'why'), n)) for n in NEGATIVE]}

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        return x
    f = ROOT / 'storm_viewer' / 'site' / 'findings.json'
    f.write_text(json.dumps(clean(out), separators=(',', ':'), allow_nan=False, ensure_ascii=False))
    print('wrote', f, f'{f.stat().st_size / 1e3:.0f} kB')


if __name__ == '__main__':
    main()

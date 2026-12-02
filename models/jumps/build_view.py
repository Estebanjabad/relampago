"""Build storm_viewer/site/jumps.json for the viewer's Jumps tab (Step 0: truth check).

Per storm day (split at 12 UTC, like Findings): the regional LMA rate per minute with regional jumps, and every LMA
cell that could jump (peak 2-min rate >= 10/min, alive >= 15 min) with its per-minute counts and its jumps.
Run after models/jumps/truth.py:  python -P models/jumps/build_view.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

CACHE = ROOT / 'models' / 'cache' / 'jumps'
OUT = ROOT / 'storm_viewer' / 'site' / 'jumps.json'
MIN = 60_000_000_000


def main():
    C = pd.read_parquet(CACHE / 'lma_cells.parquet')
    T = pd.read_parquet(CACHE / 'truth_jumps.parquet')
    RJ = pd.read_parquet(CACHE / 'region_jumps.parquet')
    REG = pd.read_parquet(CACHE / 'region_lma.parquet')

    G = pd.read_parquet(CACHE / 'glm_objects.parquet', columns=['time_ns', 'obj', 'cx', 'cy', 'glm_1m']).merge(
        pd.read_parquet(ROOT / 'models' / 'preds' / 'abl_simple5_link6_obj_obj.parquet', columns=['time_ns', 'obj', 'pred']),
        on=['time_ns', 'obj'])
    OP = pd.read_parquet(CACHE / 'op_alerts.parquet'); OP = OP[OP.definition == 'sustained2']   # alert strips: operating points for lasting jumps
    TH = pd.read_parquet(CACHE / 'truth_hits.parquet'); TH = TH[TH.definition == 'sustained2']
    DETS = ['glm', 'pred', 'clf']
    life = C.groupby('cell').size()
    peak = C.groupby('cell').r2.max()
    keep = peak[(peak >= 10) & (life >= 15)].index
    C = C[C.cell.isin(keep)].reset_index(drop=True)
    # nearest GLM object (<= 15 km) per cell minute: its raw GLM and the model's predicted LMA rate (display only)
    m = C[['cell', 'time_ns', 'cx', 'cy']].reset_index().merge(G, on='time_ns', suffixes=('', '_g'))
    m['d'] = np.hypot(m.cx - m.cx_g, m.cy - m.cy_g)
    m = m[m.d <= 15].sort_values('d').drop_duplicates('index').set_index('index')
    C['g'] = m.glm_1m.reindex(C.index).fillna(0).to_numpy()
    C['p'] = m.pred.reindex(C.index).fillna(0).to_numpy()
    # operating-point alerts near a cell (<= 15 km, same minute) -> nearest cell
    a = OP[OP.detector.isin(DETS)][['time_ns', 'cx', 'cy', 'detector', 'hit']].reset_index(drop=True).reset_index().merge(
        C[['cell', 'time_ns', 'cx', 'cy']], on='time_ns', suffixes=('', '_c'))
    a['d'] = np.hypot(a.cx - a.cx_c, a.cy - a.cy_c)
    a = a[a.d <= 15].sort_values('d').drop_duplicates('index')
    det_hits = TH[TH.detector.isin(DETS)].pivot_table(index=['cell', 'time_ns'], columns='detector', values='detected', aggfunc='first')
    first = C.groupby('cell').time_ns.min()
    day_of = lambda ns: pd.to_datetime(ns - 12 * 3600 * 10**9, utc=True).normalize()   # storm day starts 12 UTC
    cell_day = day_of(first.to_numpy())
    days = []
    for d in sorted(set(cell_day)):
        cells = first.index[cell_day == d]
        sub = C[C.cell.isin(cells)]
        t0 = int(sub.time_ns.min()) - 10 * MIN
        t1 = int(sub.time_ns.max()) + 10 * MIN
        r = REG[(REG.time_ns >= t0) & (REG.time_ns <= t1)]
        grid = np.arange(t0, t1 + MIN, MIN)
        rn = pd.Series(r.n_1m.to_numpy(), index=r.time_ns.to_numpy()).reindex(grid)   # NaN = not covered
        rj = RJ[(RJ.time.astype('int64') >= t0) & (RJ.time.astype('int64') <= t1)]
        out_cells = []
        for c in cells:
            s = sub[sub.cell == c].sort_values('time_ns')
            c0 = int(s.time_ns.iloc[0])
            tj = T[T.cell == c]
            ac = a[a.cell == c]
            j2t = tj[tj.definition == 'schultz2'].time_ns
            lasting = set(tj[tj.definition == 'sustained2'].time_ns)
            out_cells.append({
                'g': s.g.round(0).astype(int).tolist(), 'p': s.p.round(1).tolist(),
                'al': [[int((t - c0) // MIN), DETS.index(d), int(h)] for t, d, h in zip(ac.time_ns, ac.detector, ac.hit)],
                'jl': [int(t in lasting) for t in j2t],
                'jd': [[int(bool(det_hits.loc[(c, t), d])) if (c, t) in det_hits.index else 0 for d in DETS] for t in j2t],
                'id': int(c), 'o': (c0 - t0) // MIN, 'n': s.n_1m.astype(int).tolist(),
                'dist': round(float(np.hypot(s.cx, s.cy).median()), 0),
                'j2': ((tj[tj.definition == 'schultz2'].time_ns - c0) // MIN).astype(int).tolist(),
                'j3': ((tj[tj.definition == 'chronis3'].time_ns - c0) // MIN).astype(int).tolist(),
                'st': bool(tj.station_change.any()),
            })
        out_cells.sort(key=lambda x: x['o'])
        days.append({
            'day': d.strftime('%Y-%m-%d'), 't0': pd.Timestamp(t0, tz='UTC').isoformat(),
            'reg': [None if not np.isfinite(v) else int(v) for v in rn.to_numpy()],
            'rj2': ((rj[rj.definition == 'schultz2'].time.astype('int64') - t0) // MIN).astype(int).tolist(),
            'rj3': ((rj[rj.definition == 'chronis3'].time.astype('int64') - t0) // MIN).astype(int).tolist(),
            'cells': out_cells,
        })
    allT = T.copy()
    summary = {d: int((allT.definition == d).sum()) for d in ('schultz2', 'chronis3', 'sustained2', 'sustained3', 'obj2', 'obj2s')}
    summary['region_schultz2'] = int((RJ.definition == 'schultz2').sum())
    summary['region_chronis3'] = int((RJ.definition == 'chronis3').sum())
    summary['cells_shown'] = int(len(keep))
    summary['groups'] = int(T[T.definition == 'schultz2'].cv_group.nunique())
    cmp = pd.read_csv(CACHE / 'compare_summary.csv')
    keepc = ['definition', 'detector', 'pod', 'pod_lo', 'pod_hi', 'fa_per_h', 'fa_lo', 'fa_hi', 'far', 'csi', 'alerts', 'hits', 'truth',
             'dpod_vs_glm', 'dpod_vs_glm_lo', 'dpod_vs_glm_hi', 'dpod_vs_glm_pbetter', 'dpod_vs_pred', 'dpod_vs_pred_lo', 'dpod_vs_pred_hi', 'dpod_vs_pred_pbetter']
    # lasting 3σ truth came from separate runs (suffix s3 at ±2 min, tol5s3 at ±5 min): merged in here
    rd = lambda run: pd.read_csv(CACHE / f'compare_summary_{run}.csv')[keepc]
    curves = json.loads((CACHE / 'curves.json').read_text())
    for run in ('s3', 'obj'):
        curves['curves'].update(json.loads((CACHE / f'curves_{run}.json').read_text())['curves'])
    results = {'operating': json.loads(pd.concat([cmp[keepc], rd('s3'), rd('obj')]).round(4).to_json(orient='records')),
               'curves': curves,
               'diag': json.loads((CACHE / 'diagnostics.json').read_text()),
               'variants': {'tol5': json.loads(pd.concat([rd('tol5'), rd('tol5s3'), rd('tol5obj')]).round(4).to_json(orient='records')),
                            'lead10': json.loads(rd('lead10').round(4).to_json(orient='records'))},
               'lead': json.loads((CACHE / 'lead_stats_lead10.json').read_text()),
               'why': json.loads((CACHE / 'why_low.json').read_text())}
    OUT.write_text(json.dumps({'built': pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC'),
                               'summary': summary, 'results': results, 'days': days}, separators=(',', ':')))
    print(f'{OUT}: {len(days)} days, {len(keep)} cells, {OUT.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()

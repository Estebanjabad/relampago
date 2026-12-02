"""Step 3 diagnostics: timing tolerance, sustained vs brief truth jumps, regional version."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import jumps as J, detect as D

C = D.CACHE
import json
OUT = {'tolerance': {}, 'sustained': {}, 'regional': {}}
op = pd.read_parquet(C / 'op_alerts.parquet'); TJ = pd.read_parquet(C / 'truth_jumps.parquet')
H = D.active_hours()
T = TJ[TJ.definition == 'schultz2'].reset_index(drop=True)
print('1) POD (FA/h) of the operating points vs matching tolerance, schultz2')
for det in ('glm', 'pred', 'clf'):
    A = op[(op.detector == det) & (op.definition == 'schultz2')].reset_index(drop=True)
    out = []
    for tol, km in ((2, 15), (5, 15), (10, 20)):
        s = D.score(A, T, H, tol_min=tol, tol_km=km); OUT['tolerance'].setdefault(det, []).append([tol, km, round(s['pod'], 3), round(s['fa_per_h'], 3)]); out.append(f'+-{tol} min/{km:g} km: {s["pod"]:.2f} ({s["fa_per_h"]:.2f})')
    print(f'   {det:5s}', ' | '.join(out))

print('\n2) sustained vs brief truth jumps (LMA cell rate 6-15 min after the jump vs 10 min before)')
L = pd.read_parquet(C / 'lma_cells.parquet', columns=['cell', 'time_ns', 'n_1m'])
L = L.set_index(['cell', 'time_ns']).n_1m
def mean_rate(c, t0, a, b):
    v = [L.get((c, t0 + m * J.MIN), np.nan) for m in range(a, b)]
    return np.nanmean(v) if np.isfinite(v).any() else np.nan
T['before'] = [mean_rate(c, t, -12, -2) for c, t in zip(T.cell, T.time_ns)]
T['after'] = [mean_rate(c, t, 6, 16) for c, t in zip(T.cell, T.time_ns)]
T['sustained'] = T.after >= 1.5 * T.before
print(f'   sustained (rate after >= 1.5x before): {T.sustained.mean():.2f} of jumps; median after/before {np.nanmedian(T.after / T.before.clip(lower=1)):.2f}')
th = pd.read_parquet(C / 'truth_hits.parquet'); th = th[th.definition == 'schultz2']
for det in ('glm', 'pred', 'clf'):
    h = th[th.detector == det].merge(T[['cell', 'time_ns', 'sustained', 'r2']], on=['cell', 'time_ns'])
    big = h.r2 >= h.r2.median()
    OUT['sustained'][det] = [round(h[h.sustained].detected.mean(), 3), round(h[~h.sustained].detected.mean(), 3)]
    print(f'   {det:5s} POD sustained {h[h.sustained].detected.mean():.2f}  brief {h[~h.sustained].detected.mean():.2f} | '
          f'rate >= median ({h.r2.median():.0f}/min) {h[big].detected.mean():.2f}  below {h[~big].detected.mean():.2f}')

print('\n3) regional (whole 100 km) jump rule, truth = regional LMA jumps')
reg = pd.read_parquet(C / 'region_lma.parquet')
RJ = pd.read_parquet(C / 'region_jumps.parquet')
mt = pd.read_parquet(ROOT / 'models/cache/paper_link6/minute_table.parquet', columns=['time', 'glm'])
pr = pd.read_parquet(ROOT / 'models/preds/abl_simple5_link6.parquet')
reg = reg[['time', 'time_ns', 'cell']].merge(mt, on='time', how='left').merge(pr[['time', 'combined']], on='time', how='left')
for det, col, acts in (('glm', 'glm', [2.5, 5, 8, 12]), ('pred', 'combined', [10, 20, 30, 50])):
    s = J.series_stats(reg.assign(rate=reg[col].fillna(0))[['cell', 'time_ns', 'rate']].copy(), rate_col='rate')
    s['cx'] = 0.0; s['cy'] = 0.0
    for d in J.DEFS:
        Td = RJ[RJ.definition == d].assign(time_ns=lambda x: x.time.astype('int64'), cx=0.0, cy=0.0).reset_index(drop=True)
        best = []
        for k in D.KS:
            for act in acts:
                A = s.loc[J.jumps_from_candidates(s, J.candidates(s, k, act)), ['time_ns', 'cx', 'cy']].reset_index(drop=True)
                best.append(D.score(A, Td, H, spatial=False) | dict(k=k, act=act))
        b = pd.DataFrame(best)
        f1 = D.pareto(b)
        p1 = f1[f1.fa_per_h <= 1].pod.max() if (f1.fa_per_h <= 1).any() else 0
        p2 = f1[f1.fa_per_h <= 2].pod.max() if (f1.fa_per_h <= 2).any() else 0
        OUT['regional'][f'{det}_{d}'] = [len(Td), round(float(p1), 3), round(float(p2), 3)]
        print(f'   {det:5s} {d:9s} ({len(Td)} jumps): best POD at <=1 FA/h {p1:.2f}, at <=2 FA/h {p2:.2f}')

OUT['sustained_share'] = round(float(T.sustained.mean()), 3)
(C / 'diagnostics.json').write_text(json.dumps(OUT))
print('saved diagnostics.json')

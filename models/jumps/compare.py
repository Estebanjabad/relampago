"""Step 3: compare the jump detectors at operating points chosen on training storms only, with a storm bootstrap.

  glm   jump rule on raw GLM per object (k, act chosen per outer fold on the other folds)
  pred  jump rule on the final model's predicted LMA rate per object (same selection)
  clf   LightGBM jump classifier (threshold chosen per outer fold by inner CV; classifier.py)
  clf_nopred  same classifier without the estimator inputs
Budget: at most BUDGET false alerts per active hour on the training folds. Outer folds: outer_folds.csv.
Bootstrap: storm groups resampled 2000 times; POD = hits / jumps, FA/h = false alerts / active hours, pooled.
Outputs: compare_summary.csv, op_alerts.parquet (operating alerts with hit flags), truth_hits.parquet, curves.json
Run: python -P models/jumps/compare.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import jumps as J
import detect as D
import classifier as Cf

CACHE = D.CACHE
BUDGET = 1.0
NAMES = {'glm': 'Jump rule on raw GLM', 'pred': 'Jump rule on the model’s LMA rate', 'clf': 'Jump classifier',
         'clf_nopred': 'Jump classifier without model rate'}


def main():
    G = D.object_table()
    fold = pd.read_csv(CACHE / 'outer_folds.csv', dtype={'cv_group': str}).set_index('cv_group').fold
    TJ = pd.read_parquet(CACHE / 'truth_jumps.parquet'); TJ['fold'] = TJ.cv_group.map(fold).astype(int)
    reg = pd.read_parquet(CACHE / 'region_lma.parquet')
    mt = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper_link6' / 'minute_table.parquet', columns=['time', 'cv_group'])
    reg['cv_group'] = reg.time.map(mt.set_index('time').cv_group)
    hours_g = reg[reg.r2 >= 10].groupby('cv_group').size() / 60
    H = float(hours_g.sum())
    fold_hours = hours_g.groupby(hours_g.index.map(fold)).sum()

    S = {det: D.prepare(G, {'glm': 'glm_1m', 'pred': 'pred'}[det]) for det in ('glm', 'pred')}
    for s in S.values():
        s['fold'] = s.cv_group.map(fold).astype(int)
    grid_alerts = {(det, k, act): D.alerts(S[det], k, act).assign(fold=lambda a: a.cv_group.map(fold).astype(int))
                   for det in S for k in D.KS for act in D.ACTS[det]}
    oof = pd.read_parquet(D.out('classifier_oof.parquet'))
    thr = json.loads(D.out('classifier_thresholds.json').read_text())
    Sc = S['glm'][['cell', 'time_ns', 'cx', 'cy', 'cv_group', 'seg', 'merge_recent', 'fold']].merge(
        oof.drop(columns=['cv_group', 'fold']), on=['cell', 'time_ns'], how='left')

    summary, op_rows, th_rows, curves = [], [], [], {}
    rng = np.random.default_rng(0)
    groups = sorted(set(TJ.cv_group) | set(hours_g.index))
    boot = [rng.choice(groups, len(groups)) for _ in range(2000)]
    for d in J.TRUTH_DEFS:
        T = TJ[TJ.definition == d].reset_index(drop=True)
        ops, chosen_settings = {}, {}
        for det in ('glm', 'pred'):
            parts, picks = [], []
            for f in range(5):
                tr = [x for x in range(5) if x != f]
                Ttr, Htr = T[T.fold.isin(tr)], float(fold_hours.reindex(tr).sum())
                best = None
                for k in D.KS:
                    for act in D.ACTS[det]:
                        A = grid_alerts[(det, k, act)]
                        sc = D.score(A[A.fold.isin(tr)], Ttr, Htr)
                        if sc['fa_per_h'] <= BUDGET and (best is None or (sc['pod'], -sc['fa_per_h']) > (best[0], best[1])):
                            best = (sc['pod'], -sc['fa_per_h'], k, act)
                k, act = (best[2], best[3]) if best else (D.KS[-1], D.ACTS[det][-1])
                picks.append(f'k={k:g} act={act:g}')
                A = grid_alerts[(det, k, act)]; parts.append(A[A.fold == f])
            ops[det] = pd.concat(parts); chosen_settings[det] = picks
        for v in ('clf', 'clf_nopred'):
            col = f'{v}_{d}'
            score = Sc[col].to_numpy()
            parts = []
            for f in range(5):
                A = Cf.alerts_from_score(Sc, np.nan_to_num(score, nan=-1), thr[col][f])
                parts.append(A[Sc.fold.to_numpy()[A.index] == f])
            ops[v] = pd.concat(parts); chosen_settings[v] = [f'p>{t:.3f}' for t in thr[col]]

        # score, per-group tallies, bootstrap
        tallies = {}
        for det, A in ops.items():
            A = A.reset_index(drop=True)
            ma, mt_, dts = D.match_alerts(A, T)
            sc = D.score(A, T, H)
            hits_g = pd.Series(mt_, index=T.cv_group).groupby(level=0).sum()
            fa_g = pd.Series(~ma, index=A.cv_group.to_numpy()).groupby(level=0).sum()
            tallies[det] = (hits_g, fa_g)
            op_rows.append(A.assign(detector=det, definition=d, hit=ma))
            th_rows.append(T[['cell', 'time_ns', 'cv_group']].assign(detector=det, definition=d, detected=mt_))
            summary.append(dict(definition=d, detector=det, settings='; '.join(chosen_settings[det]), **sc))
        jumps_g = T.cv_group.value_counts()
        def pooled(det, gs):
            h, fa = tallies[det]
            return h.reindex(gs, fill_value=0).sum() / max(1, jumps_g.reindex(gs, fill_value=0).sum()), \
                fa.reindex(gs, fill_value=0).sum() / hours_g.reindex(gs, fill_value=0).sum()
        for det in ops:
            b = np.array([pooled(det, gs) for gs in boot])
            row = next(r for r in summary if r['definition'] == d and r['detector'] == det)
            row.update(pod_lo=np.quantile(b[:, 0], .025), pod_hi=np.quantile(b[:, 0], .975),
                       fa_lo=np.quantile(b[:, 1], .025), fa_hi=np.quantile(b[:, 1], .975))
            for ref in ('glm', 'pred'):
                if det in ('clf', 'clf_nopred'):
                    diff = np.array([pooled(det, gs)[0] - pooled(ref, gs)[0] for gs in boot])
                    row[f'dpod_vs_{ref}'] = row['pod'] - next(r for r in summary if r['definition'] == d and r['detector'] == ref)['pod']
                    row[f'dpod_vs_{ref}_lo'], row[f'dpod_vs_{ref}_hi'] = np.quantile(diff, [.025, .975])
                    row[f'dpod_vs_{ref}_pbetter'] = float((diff > 0).mean())

        # descriptive curves (Pareto fronts over each detector's knob, all storms)
        g1 = pd.read_csv(D.out('step1_grid.csv')); g2 = pd.read_csv(D.out('step2_results.csv'))
        cd = {}
        for det in ('glm', 'pred'):
            fr = D.pareto(g1[(g1.detector == det) & (g1.definition == d)])
            cd[det] = fr[['fa_per_h', 'pod']].round(4).values.tolist()
        for v in ('clf', 'clf_nopred'):
            fr = D.pareto(g2[(g2.detector == v) & (g2.definition == d) & g2.setting.str.startswith('thr=')])
            cd[v] = fr[['fa_per_h', 'pod']].round(4).values.tolist()
        curves[d] = cd

    Sm = pd.DataFrame(summary)
    Sm.to_csv(D.out('compare_summary.csv'), index=False)
    pd.concat(op_rows, ignore_index=True).to_parquet(D.out('op_alerts.parquet'))
    pd.concat(th_rows, ignore_index=True).to_parquet(D.out('truth_hits.parquet'))
    D.out('curves.json').write_text(json.dumps({'curves': curves, 'active_hours': H, 'budget': BUDGET, 'lead': D.LEAD, 'lag': D.LAG, 'km': D.TOL_KM}))
    pd.set_option('display.width', 200)
    for d in J.TRUTH_DEFS:
        print(f'\n=== {d}: operating points (chosen on training storms, budget {BUDGET} FA per active hour)')
        for _, r in Sm[Sm.definition == d].iterrows():
            extra = ''
            if 'dpod_vs_glm' in r and pd.notna(r.get('dpod_vs_glm')):
                extra = (f' | vs GLM {r.dpod_vs_glm:+.2f} [{r.dpod_vs_glm_lo:+.2f},{r.dpod_vs_glm_hi:+.2f}] {100 * r.dpod_vs_glm_pbetter:.0f}%'
                         f' | vs model rule {r.dpod_vs_pred:+.2f} [{r.dpod_vs_pred_lo:+.2f},{r.dpod_vs_pred_hi:+.2f}] {100 * r.dpod_vs_pred_pbetter:.0f}%')
            print(f'  {r.detector:10s} POD {r.pod:.2f} [{r.pod_lo:.2f},{r.pod_hi:.2f}]  FA/h {r.fa_per_h:.2f} [{r.fa_lo:.2f},{r.fa_hi:.2f}]  '
                  f'FAR {r.far:.2f}  CSI {r.csi:.2f}  dt {r.median_dt:+.0f}{extra}')
            print(f'             settings: {r.settings}')


if __name__ == '__main__':
    main()

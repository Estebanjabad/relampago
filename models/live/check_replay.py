"""Does the live runner reproduce the batch tables? Compare a replay (live_surge.py archive) with the batch objects.

Batch: the thesis-rule tables (objects.parquet), surge inputs from surge_sites.object_feats, probabilities from the same
model; recent merges and alerts with the same rules as the live runner. Objects are matched on (minute, centroid).
Reports the share of live object-minutes matched, the largest differences per input, probability differences, and the
alerts of both runs.
Run: python -E -P models/live/check_replay.py <replay_out_dir> [batch_tables_dir]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'models' / 'houston')); sys.path.insert(0, str(ROOT / 'relampago_final_model'))
import joblib
import numpy as np
import pandas as pd

import surge_sites as SS

HERE = Path(__file__).resolve().parent
MIN = SS.MIN


def batch_alerts(B, thr):
    B = B.sort_values(['obj', 'time_ns']).reset_index(drop=True)
    al = np.zeros(len(B), bool); state = {}
    for i, (o, t, sc, p) in enumerate(zip(B.obj, B.time_ns, B.scored, B.p)):
        last, above, la = state.get(o, (None, False, None))
        on = bool(sc and p >= thr); prev_on = above and last == t - MIN
        if on and not prev_on and (la is None or t - la >= 10 * MIN):
            al[i] = True; la = t
        if sc:
            state[o] = (t, on, la)
    B['alert'] = al
    return B


def main():
    out = Path(sys.argv[1]).expanduser()
    tables = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path.home() / 'relampago_thesis_work' / 'tables' / 'train'
    M = joblib.load(HERE / 'surge_model.joblib')
    Lv = pd.read_parquet(out / 'minutes.parquet')
    t0, t1 = Lv.time_ns.min(), Lv.time_ns.max()
    O = pd.read_parquet(tables / 'objects.parquet')
    O = SS.object_feats(O.sort_values(['obj', 'time_ns']).reset_index(drop=True))
    O['recent_merge'] = SS.wsum(O.assign(mf=O.merged.astype(float)), 'mf', -9, 0) > 0
    B = O[(O.time_ns >= t0 - 30 * MIN) & (O.time_ns <= t1)].copy()
    B['scored'] = (B.age >= 9) & (B.glm_10m >= 3) & ~B.recent_merge
    B['p'] = np.where(B.scored, M['calib'].predict(M['clf'].predict_proba(B[M['feats']])[:, 1]), np.nan)
    B = batch_alerts(B, M['thr'])
    B = B[B.time_ns >= t0]
    for D in (Lv, B):
        D['kx'] = D.cx.round(3); D['ky'] = D.cy.round(3)
    J = Lv.merge(B, on=['time_ns', 'kx', 'ky'], suffixes=('_l', '_b'), how='outer', indicator=True)
    print(f'minutes {pd.Timestamp(t0, tz="UTC"):%Y-%m-%d %H:%M} .. {pd.Timestamp(t1, tz="UTC"):%H:%M} UTC | live object-minutes {len(Lv)}, '
          f'batch {len(B)} | matched {int((J._merge == "both").sum())}, live only {int((J._merge == "left_only").sum())}, '
          f'batch only {int((J._merge == "right_only").sum())}')
    J = J[J._merge == 'both']
    rows = []
    for f in M['feats'] + ['glm_10m', 'age']:
        a, b = J[f + '_l'].to_numpy(float), J[f + '_b'].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b); nanmis = int((np.isfinite(a) != np.isfinite(b)).sum())
        d = np.abs(a - b)[both]
        rows.append((f, float(d.max()) if len(d) else 0.0, int((d > 1e-6).sum()), nanmis))
    R = pd.DataFrame(rows, columns=['input', 'max_abs_diff', 'rows_differing', 'nan_mismatch']).sort_values('rows_differing', ascending=False)
    print('\ninputs that differ (all others identical):')
    print(R[(R.rows_differing > 0) | (R.nan_mismatch > 0)].to_string(index=False) or '  none')
    sc = J.scored_l & J.scored_b
    dp = np.abs(J.p_l - J.p_b)[sc]
    print(f'\nscored in both: {int(sc.sum())} | scored-flag disagreements: {int((J.scored_l != J.scored_b).sum())} | '
          f'probability |diff|: max {dp.max():.4f}, rows > 0.001: {int((dp > 0.001).sum())}')
    la = set(zip(J.time_ns[J.alert_l], J.kx[J.alert_l])); ba = set(zip(J.time_ns[J.alert_b], J.kx[J.alert_b]))
    print(f'alerts: live {int(Lv.alert.sum())}, batch {int(B.alert.sum())}, same object-minute {len(la & ba)}')


if __name__ == '__main__':
    main()

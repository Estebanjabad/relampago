"""Checks for build_it_yourself.ipynb: compare your results with the real pipeline and the final model.
Object numbers are arbitrary, so objects are compared by which flashes they hold, and tracking by whether your numbers
and the pipeline's map one-to-one."""
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent / 'data'
MIN = 60_000_000_000
EXPECTED = {                       # final-model scores (leave-one-storm-group-out, minutes with ABI)
    'log_error_final_predictions': 0.3781,
    'glm_x_k': 0.6669,
    'plain': 0.3863,
    'offset': 0.3787,
    'average': 0.3781,
}


def _ok(flag, text):
    print(('OK    ' if flag else 'NOT YET  ') + text)
    return flag


def sample():
    """GLM flashes (in the pipeline's order), LMA flashes and the minutes of the sample"""
    glm = pd.read_parquet(D / 'glm_flashes.parquet'); lma = pd.read_parquet(D / 'lma_flashes.parquet')
    E = pd.read_parquet(D / 'expected_objects.parquet')
    minutes = np.sort(E.time_ns.unique())
    minutes = np.arange(minutes[0], minutes[-1] + MIN, MIN)
    return glm, lma, minutes


def _expected_members():
    return pd.read_parquet(D / 'expected_members.parquet')


def clusters(fn, every=7):
    """fn(xy) -> one label per point. Tested on every 7th minute's 10-min window of GLM flashes."""
    glm, _, minutes = sample(); t = glm.time.astype('int64').to_numpy(); xy = glm[['x', 'y']].to_numpy()
    M = _expected_members(); bad = n = 0
    for m in minutes[::every]:
        idx = np.flatnonzero((t >= m + MIN - 10 * MIN) & (t < m + MIN))
        if not len(idx):
            continue
        lab = np.asarray(fn(xy[idx]))
        mine = {frozenset(idx[lab == v]) for v in np.unique(lab)}
        e = M[M.time_ns == m]
        theirs = {frozenset(g.flash) for _, g in e.groupby('obj')}
        n += 1; bad += mine != theirs
    return _ok(bad == 0, f'clusters: {n - bad} of {n} test minutes give exactly the pipeline\'s clusters')


def _mapping(members):
    """your object number -> the pipeline's, from shared (minute, flash) rows"""
    M = _expected_members()
    J = members.merge(M, on=['time_ns', 'flash'], suffixes=('_you', '_pipe'), how='outer', indicator=True)
    both = J[J._merge == 'both']
    a = both.groupby('obj_you').obj_pipe.nunique(); b = both.groupby('obj_pipe').obj_you.nunique()
    return J, both, a, b


def objects(members):
    """members: DataFrame with columns time_ns, obj (your object number), flash (row number in glm)"""
    J, both, a, b = _mapping(members)
    ok1 = _ok((J._merge == 'both').all(), f'flash-minutes: {len(both)} shared, {int((J._merge == "left_only").sum())} only yours, '
              f'{int((J._merge == "right_only").sum())} only the pipeline\'s')
    ok2 = _ok((a == 1).all() and (b == 1).all(), f'tracking: {int((a == 1).sum())} of {len(a)} of your objects are one pipeline '
              f'object all their life ({int((b == 1).sum())} of {len(b)} the other way)')
    return ok1 and ok2


def _to_pipe(members, df):
    _, both, _, _ = _mapping(members)
    m = both.groupby('obj_you').obj_pipe.first()
    return df.assign(obj=df.obj.map(m))


def lma_counts(members, counts):
    """counts: DataFrame time_ns, obj (yours), lma = LMA flashes assigned to that object in that minute"""
    E = pd.read_parquet(D / 'expected_objects.parquet')[['time_ns', 'obj', 'lma']]
    c = _to_pipe(members, counts)
    J = E.merge(c, on=['time_ns', 'obj'], suffixes=('_pipe', '_you'), how='left').fillna({'lma_you': 0})
    same = (J.lma_pipe == J.lma_you)
    return _ok(same.all(), f'LMA target: {int(same.sum())} of {len(J)} object-minutes match '
               f'({int(J.lma_you.sum())} vs {int(J.lma_pipe.sum())} flashes assigned)')


def features(members, F):
    """F: DataFrame time_ns, obj (yours), glm_1m, glm_10m, cx, cy"""
    E = pd.read_parquet(D / 'expected_objects.parquet')
    J = E.merge(_to_pipe(members, F), on=['time_ns', 'obj'], suffixes=('_pipe', '_you'))
    ok = len(J) == len(E)
    for c in ('glm_1m', 'glm_10m', 'cx', 'cy'):
        good = np.isclose(J[c + '_pipe'], J[c + '_you'], atol=1e-6)
        ok &= _ok(good.all(), f'{c}: {int(good.sum())} of {len(E)} object-minutes match')
    return ok


def value(name, x, tol=0.002):
    e = EXPECTED[name]
    return _ok(abs(x - e) <= tol, f'{name}: yours {x:.4f}, final model {e:.4f}')

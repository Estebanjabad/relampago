"""Writes learn/build_it_yourself.ipynb (exercises) and learn/solutions.ipynb (same notebook, answers filled in).
Run: python -E -P learn/make_notebooks.py   (from relampago_final_model/)"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
CELLS = []
md = lambda s: CELLS.append(('md', s.strip()))
code = lambda s: CELLS.append(('code', s.strip()))
ex = lambda stub, sol: CELLS.append(('ex', stub.strip(), sol.strip()))

md(r"""
# Build the RELAMPAGO flash-rate model yourself

By the end you will have written the final model from scratch: the storm objects, the target, the baseline, the score
and the two LightGBM models. After every exercise a check compares your result with the real pipeline or the
final model, and prints **OK** when it matches.

How to use it: read the text, fill in each cell marked `# TODO`, run the check below it. If you are stuck, the same
cell is answered in `solutions.ipynb`. Try first.

**Contents**
1. Storm objects from GLM flashes (on one real storm: 10 Feb 2019, 18:12–21:00 UTC)
2. The target: LMA flashes per object
3. The data table, the score (log error) and the simplest baseline
4. The model: two LightGBM regressions and their average

Part 4 runs leave-one-storm-out validation, about 2 minutes per model on 16 cores.
""")
code(r"""
import sys
sys.path.insert(0, '..')                      # metrics.py of the final model
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import lightgbm as lgb
import metrics as MET
import check
MIN = 60_000_000_000                          # one minute in nanoseconds (times are handled as int64 ns)
""")

md(r"""
## 1. Storm objects

GLM sees flashes, not storms. The model works per **storm object**: every minute, take the GLM flashes of the last
10 minutes and group flashes that are close together.

**Rule:** two flashes are *linked* if they are less than 6 km apart. An object is a chain of linked flashes, so it can
be much wider than 6 km. In graph terms: flashes are nodes, links are edges, and an object is a *connected component*.

The sample: `glm` holds the cleaned GLM flashes of one storm, `x`, `y` in km from the LMA network centre (east,
north). The flashes are sorted by time; their row number identifies them throughout part 1.
""")
code(r"""
glm, lma, minutes = check.sample()
print(len(glm), 'GLM flashes,', len(lma), 'LMA flashes,', len(minutes), 'minutes')
glm.head()
""")
md(r"""
### Exercise A: group one minute's flashes
Write `clusters(xy)`: given an array of points (n × 2, km), return one integer label per point, such that linked points
(closer than `link_km`) share a label.

*Hint:* `cKDTree(xy).query_pairs(link_km, output_type='ndarray')` returns all pairs (i, j) closer than `link_km`.
Make a sparse n × n adjacency matrix from them (`coo_matrix`) and call `connected_components(adj, directed=False)`.
A minute with no pairs: every flash is its own cluster.
""")
ex(r"""
def clusters(xy, link_km=6.0):
    # TODO: return an array of labels (0, 1, 2, ...), one per point
    raise NotImplementedError
""", r"""
def clusters(xy, link_km=6.0):
    n = len(xy)
    pairs = cKDTree(xy).query_pairs(link_km, output_type='ndarray')
    if len(pairs) == 0:
        return np.arange(n)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(adj, directed=False)[1]
""")
code("check.clusters(clusters)")

md(r"""
### Exercise B: track objects from minute to minute
Each minute the window moves on: new flashes enter, flashes older than 10 minutes leave, and the clusters are formed
again. To give an object a life (an age, a history), each new cluster inherits the number of the previous-minute
object it **shares the most flashes with**.

The exact rule (the checks need it exactly):
1. For minute `m` (an int64 ns time), the window is the flashes with `m + 1 min − 10 min ≤ time < m + 1 min`.
   If it is empty, forget the previous minute and go on.
2. Cluster the window (`clusters`).
3. Votes: for each flash that already had an object number last minute, add one vote for (its new cluster, its old
   number).
4. Sort the claims `(votes, cluster, old number)` in descending order. Go through them: a cluster takes an old number
   if neither the cluster nor the number is taken yet. (One old object can continue in only one cluster: when a storm
   splits, the bigger part keeps the number.)
5. Clusters left without a number get new numbers `next_id, next_id + 1, …`, in order of cluster label.
6. Remember each flash's number for the next minute.

Return a DataFrame with one row per (minute, flash): `time_ns`, `obj`, `flash` (the flash's row number in `glm`).
""")
ex(r"""
def build_objects(glm, minutes):
    t = glm.time.astype('int64').to_numpy()
    xy = glm[['x', 'y']].to_numpy()
    prev, next_id, rows = {}, 0, []           # prev: flash row number -> object number last minute
    for m in minutes:
        # TODO: steps 1-6 above; append pd.DataFrame({'time_ns': m, 'obj': labels, 'flash': idx}) to rows
        raise NotImplementedError
    return pd.concat(rows, ignore_index=True)
""", r"""
def build_objects(glm, minutes):
    t = glm.time.astype('int64').to_numpy()
    xy = glm[['x', 'y']].to_numpy()
    prev, next_id, rows = {}, 0, []           # prev: flash row number -> object number last minute
    for m in minutes:
        idx = np.flatnonzero((t >= m + MIN - 10 * MIN) & (t < m + MIN))
        if len(idx) == 0:
            prev = {}
            continue
        comp = clusters(xy[idx])
        votes = {}
        for c, f in zip(comp, idx):
            if f in prev:
                votes[(c, prev[f])] = votes.get((c, prev[f]), 0) + 1
        claims = sorted(((cnt, c, pid) for (c, pid), cnt in votes.items()), reverse=True)
        cid, used = {}, set()
        for cnt, c, pid in claims:
            if c not in cid and pid not in used:
                cid[c] = pid
                used.add(pid)
        for c in range(comp.max() + 1):
            if c not in cid:
                cid[c] = next_id
                next_id += 1
        labels = np.array([cid[c] for c in comp])
        prev = dict(zip(idx, labels))
        rows.append(pd.DataFrame({'time_ns': m, 'obj': labels, 'flash': idx}))
    return pd.concat(rows, ignore_index=True)
""")
code(r"""
members = build_objects(glm, minutes)
print(members.obj.nunique(), 'objects')
check.objects(members)
""")

md(r"""
## 2. The target: LMA flashes per object

The model learns, for each object and minute, how many flashes the LMA saw *in that object*. Each LMA flash of
minute `m` (`m ≤ time < m + 1 min`) goes to the object of the **nearest GLM flash in that minute's window**, if that
GLM flash is within 15 km. LMA flashes with no GLM flash within 15 km are "background" (a separate small model handles
them).

### Exercise C
Return a DataFrame `time_ns`, `obj`, `lma` (number of LMA flashes assigned).

*Hint:* per minute, build a `cKDTree` on the window's GLM flashes (in the order they appear in `members`), then
`tree.query(points, distance_upper_bound=15.0)`: points with nothing in range get distance `inf`.
""")
ex(r"""
def assign_lma(glm, lma, members):
    # TODO
    raise NotImplementedError
""", r"""
def assign_lma(glm, lma, members):
    xy = glm[['x', 'y']].to_numpy()
    lt = lma.time.astype('int64').to_numpy()
    lxy = lma[['x', 'y']].to_numpy()
    out = []
    for m, g in members.groupby('time_ns'):
        sel = (lt >= m) & (lt < m + MIN)
        if not sel.any():
            continue
        d, j = cKDTree(xy[g.flash.to_numpy()]).query(lxy[sel], distance_upper_bound=15.0)
        hit = np.isfinite(d)
        obj = g.obj.to_numpy()[j[hit]]
        n = pd.Series(obj).value_counts()
        out.append(pd.DataFrame({'time_ns': m, 'obj': n.index, 'lma': n.to_numpy()}))
    return pd.concat(out, ignore_index=True)
""")
code(r"""
counts = assign_lma(glm, lma, members)
check.lma_counts(members, counts)
""")

md(r"""
### Exercise D: the first features
The model describes each object-minute with 50 inputs. The most important are the GLM rates. Compute four:
- `glm_1m`: the object's flashes in the current minute (`time ≥ m`) that are within 100 km of the centre (`distance_km ≤ 100`)
- `glm_10m`: the object's flashes in the whole 10-min window within 100 km
- `cx`, `cy`: the mean position of all the object's window flashes

(Objects use flashes out to 115 km so that storms on the edge are seen whole; the target only counts LMA flashes
within 100 km, so the rates count GLM flashes within 100 km too.)
The other inputs are built the same way: per object-minute statistics of its flashes (sizes, energies, spread,
distance), their history (lags, trends, age), the ABI cloud-top temperatures under the object, and the number of LMA
stations working. `data/feature_list.csv` lists them.
""")
ex(r"""
def object_features(glm, members):
    # TODO: one row per (time_ns, obj) with glm_1m, glm_10m, cx, cy
    raise NotImplementedError
""", r"""
def object_features(glm, members):
    g = glm.iloc[members.flash.to_numpy()]
    D = pd.DataFrame({'time_ns': members.time_ns.to_numpy(), 'obj': members.obj.to_numpy(),
                      'x': g.x.to_numpy(), 'y': g.y.to_numpy(), 'in100': (g.distance_km <= 100).to_numpy()})
    D['now100'] = (g.time.astype('int64').to_numpy() >= D.time_ns.to_numpy()) & D.in100
    return D.groupby(['time_ns', 'obj']).agg(glm_1m=('now100', 'sum'), glm_10m=('in100', 'sum'),
                                             cx=('x', 'mean'), cy=('y', 'mean')).reset_index()
""")
code("check.features(members, object_features(glm, members))")

md(r"""
## 3. The data table, the score and the baseline

From here on we use the full tables the pipeline built for the whole season, with all 50 inputs:
- `T` (minutes): one row per minute, with the regional LMA count `lma`, the regional GLM count `glm`, the LMA
  flashes with no object nearby `lma_bg`, the storm group `cv_group` and `abi_age_min` (minutes since the last ABI scan)
- `O` (objects): one row per (minute, object), the target `lma`, the 50 inputs, and `trow` (its minute's row in `T`)

Every score uses the minutes with an ABI scan, `Tk`.
""")
code(r"""
T = pd.read_parquet('../data/minutes.parquet')
O = pd.read_parquet('../data/objects.parquet')
F = pd.read_csv('../data/feature_list.csv').feature.tolist()       # the 50 inputs, in the model's order
has = T.abi_age_min.notna().to_numpy()
Tk = T[has].reset_index(drop=True)
final = pd.read_parquet('../predictions/final_predictions.parquet').pred.to_numpy()   # from final_model.py
print(len(T), 'minutes,', len(O), 'object-minutes,', T.cv_group.nunique(), 'storm groups')
""")
md(r"""
### Exercise E: the log error
1. Sum the per-minute truth and estimate into 10-minute blocks (`time.dt.floor('10min')`), keeping only complete
   blocks (all 10 minutes present).
2. Keep the active blocks: at least 100 LMA flashes (10 per minute on average).
3. Return the root mean square of `log(1 + estimate) − log(1 + truth)`.

It measures errors as ratios: 0.378 means a typical factor of e^0.378 ≈ 1.46.
""")
ex(r"""
def log_error(T, pred):
    # TODO
    raise NotImplementedError
""", r"""
def log_error(T, pred):
    b = pd.DataFrame({'k': T.time.dt.floor('10min'), 'y': T.lma.to_numpy(), 'p': np.asarray(pred), 'n': 1}).groupby('k').sum()
    b = b[(b.n == 10) & (b.y >= 100)]
    return float(np.sqrt(np.mean((np.log1p(b.p) - np.log1p(b.y)) ** 2)))
""")
code("check.value('log_error_final_predictions', log_error(Tk, final[has]))")

md(r"""
### Exercise F: leave-one-storm-out and the simplest baseline
Validation: each storm group (a convective day) is predicted by a model trained on **the other** groups, so every
score is out of sample. `MET.logo_splits(T)` yields `(group, train_rows, test_rows)`; it also drops training minutes
within 60 min of the test group, so a storm crossing the group boundary does not leak.

Baseline: LMA = k × GLM, with k = (sum of LMA) / (sum of GLM) over the training minutes. Predict every minute of `T`
this way, then score it on the ABI minutes.
""")
ex(r"""
base = np.full(len(T), np.nan)
for g, tr, va in MET.logo_splits(T):
    pass   # TODO
check.value('glm_x_k', log_error(Tk, base[has]))
""", r"""
base = np.full(len(T), np.nan)
for g, tr, va in MET.logo_splits(T):
    k = T.lma.iloc[tr].sum() / T.glm.iloc[tr].sum()
    base[va] = k * T.glm.iloc[va].to_numpy()
check.value('glm_x_k', log_error(Tk, base[has]))
""")

md(r"""
## 4. The model

Per object-minute, LightGBM predicts the LMA count from the 50 inputs, with a **Tweedie** loss (suited to counts with
many zeros and a long tail). The regional rate of a minute = the sum over its objects + a small background model.
Two versions are averaged:
- **plain**: learns the count directly;
- **offset**: starts from `k × GLM rate` and learns only a correction factor. LightGBM's `init_score` gives each row a
  starting value on the log scale: `log(k × (glm_2m / 2 + 0.25))`, where `glm_2m / 2` is the object's GLM rate over
  the last 2 minutes and 0.25 keeps objects with no recent flash above zero. Predict with `raw_score=True`, add the
  offset back and take `exp`.

The setup below (given) keeps the ABI minutes, as the final model's 50-input version does, and fits the background
model. The settings are the final model's.
""")
code(r"""
GBM = dict(objective='tweedie', tweedie_variance_power=1.3, learning_rate=0.03, n_estimators=300, num_leaves=15,
           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, n_jobs=16,
           verbosity=-1, random_state=0)
BGP = dict(objective='tweedie', tweedie_variance_power=1.5, learning_rate=0.05, n_estimators=150, num_leaves=7,
           min_child_samples=300, n_jobs=16, verbosity=-1, random_state=0)
Tm = T[has].reset_index(drop=True)                        # minutes used (with ABI)
inv = np.full(len(T), -1); inv[np.flatnonzero(has)] = np.arange(has.sum())
Om = O[has[O.trow]].reset_index(drop=True); Om['mrow'] = inv[Om.trow]   # objects of those minutes; mrow = row in Tm
y = Om.lma.to_numpy(float)

bg = np.zeros(len(Tm))                                    # background: LMA flashes with no object nearby
for g, tr, va in MET.logo_splits(Tm):
    m = lgb.LGBMRegressor(**BGP).fit(Tm.loc[tr, ['glm_10m']], Tm.lma_bg.iloc[tr])
    bg[va] = m.predict(Tm.loc[va, ['glm_10m']])
print(len(Om), 'object-minutes')
""")
md(r"""
### Exercise G: the plain model
For each fold: train on the objects of the training minutes (`np.isin(Om.mrow, tr)`), predict the objects of the test
minutes. Then add each object's prediction to its minute (`np.bincount(Om.mrow, weights=..., minlength=len(Tm))`)
and add the background.
""")
ex(r"""
def plain_model():
    po = np.zeros(len(Om))
    for g, tr, va in MET.logo_splits(Tm):
        pass   # TODO
    return np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + bg

plain = plain_model()
check.value('plain', log_error(Tm, plain))
""", r"""
def plain_model():
    po = np.zeros(len(Om))
    for g, tr, va in MET.logo_splits(Tm):
        itr, iva = np.isin(Om.mrow, tr), np.isin(Om.mrow, va)
        if not iva.any():
            continue
        m = lgb.LGBMRegressor(**GBM).fit(Om.loc[itr, F], y[itr])
        po[iva] = m.predict(Om.loc[iva, F])
    return np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + bg

plain = plain_model()
check.value('plain', log_error(Tm, plain))
""")
md(r"""
### Exercise H: the offset model
Same loop, with `k = (LMA of the training objects) / (glm_1m of the training objects)` computed per fold.
""")
ex(r"""
def offset_model():
    po = np.zeros(len(Om))
    for g, tr, va in MET.logo_splits(Tm):
        pass   # TODO
    return np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + bg

offset = offset_model()
check.value('offset', log_error(Tm, offset))
""", r"""
def offset_model():
    po = np.zeros(len(Om))
    for g, tr, va in MET.logo_splits(Tm):
        itr, iva = np.isin(Om.mrow, tr), np.isin(Om.mrow, va)
        if not iva.any():
            continue
        k = y[itr].sum() / Om.glm_1m[itr].sum()
        off = np.log(k * (Om.glm_2m.to_numpy() / 2 + 0.25))
        m = lgb.LGBMRegressor(**GBM).fit(Om.loc[itr, F], y[itr], init_score=off[itr])
        po[iva] = np.exp(m.predict(Om.loc[iva, F], raw_score=True) + off[iva])
    return np.bincount(Om.mrow, weights=po, minlength=len(Tm)) + bg

offset = offset_model()
check.value('offset', log_error(Tm, offset))
""")
md(r"""
### Exercise I: the final model
Average the two. That is the final model on every minute with an ABI scan (the other 0.3% of minutes use the same
recipe with the 38 GLM-only inputs). Per minute, your result can differ from `final_model.py`'s stored predictions by
up to about half a flash per minute while the scores agree to four decimals: LightGBM's multithreaded arithmetic is not
exactly repeatable.
""")
ex(r"""
mine = None   # TODO
check.value('average', log_error(Tm, mine))
print('largest difference from final_model.py:', np.max(np.abs(mine - final[has])), 'flashes per minute')
""", r"""
mine = (plain + offset) / 2
check.value('average', log_error(Tm, mine))
print('largest difference from final_model.py:', np.max(np.abs(mine - final[has])), 'flashes per minute')
""")
md(r"""
## What you have built
Storm objects, the LMA target, leave-one-storm-out validation, the log error, the baseline (0.667) and the final
model (0.378). What `final_model.py` adds: the GLM-only version for minutes without ABI, and the full scores (R², storm
totals, rise correlation) in `metrics.py`. The 50 inputs come from `relampago/tables.py` (`build_objects`,
`object_history`, `l2_features`, `abi_footprint`); your `build_objects` is the same algorithm as the first.
""")


def write(name, solutions):
    nb = nbf.v4.new_notebook()
    for c in CELLS:
        if c[0] == 'md':
            nb.cells.append(nbf.v4.new_markdown_cell(c[1]))
        elif c[0] == 'code':
            nb.cells.append(nbf.v4.new_code_cell(c[1]))
        else:
            nb.cells.append(nbf.v4.new_code_cell(c[2] if solutions else c[1]))
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nbf.write(nb, HERE / name)


write('build_it_yourself.ipynb', False)
write('solutions.ipynb', True)
print('wrote build_it_yourself.ipynb and solutions.ipynb')

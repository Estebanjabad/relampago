import nbformat as nbf
S = '/tmp/claude-11239/-home-ejabad/84c06a6d-16e0-4c4f-82e9-bd7469acdef0/scratchpad'
rd = lambda f: open(f'{S}/{f}').read().strip('\n')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# NUEVO: GLM + ABI → LMA flash rate (multi-scale gridded Tweedie ensemble)

**Goal:** estimate the LMA flash count in each 15‑minute window inside the 100 km circle using only satellite data: GLM flashes (`df_glm_definitive.csv.gz`) and ABI brightness temperature (`abi_tb_relampago_con_enero26.nc`). LMA (`df_lma_definitive.csv.gz`) is used only as the target.

**Starting point:** `RELAMPAGO_Tweedie_gridded.ipynb`, which predicts LMA per 10 km cell with LightGBM‑Tweedie and sums the cells. Out of fold it reached a regional **RMSE ≈ 653, R² ≈ 0.81**. This notebook runs that model again as the reference.

**What changed, and why (each change tested with the same purged, storm‑grouped 5‑fold CV):**

| change | regional RMSE (15‑min window) |
|---|---|
| reference gridded model | 653 |
| + wider GLM neighbourhoods (5×5, 7×7), neighbourhood groups / flash area, 5×5 cold‑cloud fractions | 564 |
| + ABI cooling rates (change in min/mean Tb and cold fractions since the previous scan) | 574 |
| + GLM history (cell and 3×3 neighbourhood, 1 and 2 scans back) | 586 |
| + more regional context (total groups, cold −40/−60 area, number of cells with GLM) | 577 |
| **all of the above together** | **≈ 550** |
| + Tweedie power 1.2, colsample 0.6, min_child 30, 5‑seed bag, mean of 5/10/20 km grids (**this notebook**) | **≈ 542, R² ≈ 0.87** |

**Tried and dropped:** absolute cell x/y position (731: it memorises storm locations), features from the *next* scan (577: no gain, and not causal), Poisson objective (diverges), monotone constraints (571), linear trees (unstable), bigger trees (609).

**Read the numbers with care:** a single LightGBM seed moves RMSE by ±25, and a few storms dominate the squared error (2019‑01‑25 alone is about 30 %). That is why the models are seed‑bagged and why the last section gives bootstrap intervals over storm groups.

**Run time:** the ABI step reuses the cache `results_gridded/abi_cell_cache.npz` built by the gridded notebook, so nothing slow runs unless scans are missing. The CV ensemble takes a few minutes with 32 threads.
""")

code(r"""
import json, os, time
from datetime import timezone
from pathlib import Path

import lightgbm as lgb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from tqdm.auto import tqdm
try:
    display
except NameError:            # running outside Jupyter
    display = print

# ---- paths ----
GLM_PATH = Path('df_glm_definitive.csv.gz')
LMA_PATH = Path('df_lma_definitive.csv.gz')
ABI_PATH = Path('abi_tb_relampago_con_enero26.nc')
CACHE_PATH = Path('results_gridded/abi_cell_cache.npz')   # shared with RELAMPAGO_Tweedie_gridded: no re-read of the ABI
OUT_DIR = Path('results_nuevo')
LMA_LAT_COL, LMA_LON_COL = 'ctr_lat', 'ctr_lon'           # LMA flash centroid (target placement only)
SAVE_EVENT_PNG = False
FIT_FINAL_MODELS = True        # also fit the ensemble on all windows and save it (for use on new data)

# ---- grid / ABI cache (same as the gridded notebook, so the cache matches) ----
BASE_CELL_KM = 5.0
COLD_C = (-40, -50, -60)
CENTER_LAT, CENTER_LON, RADIUS_KM = -31.7, -64.1, 100.0
CHUNK_SCANS = 12

# ---- study design (same as the previous notebooks) ----
HALF_WINDOW = pd.Timedelta(minutes=7.5)
STUDY_START = pd.Timestamp('2018-12-01', tz='UTC')
STUDY_END = pd.Timestamp('2019-05-01', tz='UTC')
MIN_GLM_FLASHES_PER_DAY = 10
ACTIVITY_THRESHOLD_C = -40.0
EVENT_GAP_MIN = 45
DAY_START_UTC_HOUR = 15
PURGE_MINUTES = 60
OUTER_FOLDS = 5

# ---- NUEVO model ----
SCALES_KM = (5.0, 10.0, 20.0)  # one gridded model per cell size; regional estimate = mean of their cell sums
SEEDS = (0, 1, 2, 3, 4)        # seed bagging: single-seed RMSE varies by about +-25
N_JOBS = min(32, os.cpu_count() or 4)
NUEVO_PARAMS = dict(objective='tweedie', tweedie_variance_power=1.2,
                    n_estimators=300, learning_rate=0.05, num_leaves=31, max_depth=6,
                    min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                    n_jobs=N_JOBS, verbosity=-1, deterministic=True, force_col_wise=True)
# Reference model = RELAMPAGO_Tweedie_gridded (10 km, its 22 features, its settings, one seed)
REF_CELL_KM = 10.0
REF_PARAMS = dict(objective='tweedie', tweedie_variance_power=1.3,
                  n_estimators=300, learning_rate=0.05, num_leaves=31, max_depth=6,
                  min_child_samples=10, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  random_state=42, n_jobs=N_JOBS, verbosity=-1, deterministic=True, force_col_wise=True)

KM_PER_DEG = 6371.0 * np.pi / 180
NB = int(round(2 * RADIUS_KM / BASE_CELL_KM))     # base grid is NB x NB
for ck in (*SCALES_KM, REF_CELL_KM):
    f = ck / BASE_CELL_KM
    assert abs(f - round(f)) < 1e-9 and NB % round(f) == 0, f'cell size {ck} must be a multiple of {BASE_CELL_KM} dividing {2*RADIUS_KM}'
assert -50 in COLD_C and -40 in COLD_C and -60 in COLD_C
OUT_DIR.mkdir(parents=True, exist_ok=True)
""")

md("""
## Load flashes, covered windows, ABI scans

Same coverage rules as the earlier notebooks: UTC days with at least 10 GLM flashes in the circle, 15‑minute windows centred on each ABI scan, December–April.
""")
code(rd('c_load.py'))

md("""
## ABI → 5 km grids (cached)

Same code and cache as the gridded notebook. For each scan: min Tb, sum Tb, pixel count and number of pixels colder than −40/−50/−60 °C per 5 km cell. These add up exactly into 10 and 20 km cells. Only scans missing from the cache are read.
""")
code(rd('c_cache.py'))

md("""
## Windows, satellite events and CV groups

Same as before, so folds and events match the earlier notebooks: convective days are joined when an event crosses a day boundary, and training windows within 60 min of a held‑out window are dropped (purge).
""")
code(rd('c_df.py'))

md("""
## Bin GLM and LMA flashes into the 5 km base grid

Done once. Every cell size is built from these grids by summing.
""")
code(rd('c_bin.py') + r"""
for name, grid, ref in [('GLM', glm_g['count'], df.glm_count), ('LMA', lma_g['count'], df.lma_count)]:
    print(f'{name}: {int(ref.sum())} flashes in windows, {int(grid.sum())} placed in cells')
""")

md(r"""
## Features per (window, cell), for any cell size

`build_cells(cell_km)` gives one row per (window, cell). Neighbourhood sizes are counted in cells, so a 5×5 neighbourhood is 25 km at 5 km cells and 100 km at 20 km cells; the three scales therefore see different spatial contexts, which is part of why averaging them helps.

* **Reference features (22)**, as in the gridded notebook: GLM count / area / energy / groups in the cell, ABI min/mean Tb, cold fractions, 3×3 GLM and cold cloud, previous‑scan GLM, distance from the LMA centre, regional context.
* **New spatial:** GLM count in 5×5 and 7×7 neighbourhoods (GLM locations are off by several km and big flashes span cells), groups and mean flash area in 3×3, 5×5 min Tb and cold −40/−60 fractions, 3×3 mean Tb.
* **New ABI time features:** change in cell min/mean Tb, cold −40/−60 fraction and 3×3 min Tb since the previous scan (cooling tops mean growing updrafts).
* **New GLM history:** cell GLM 2 scans back, 3×3 GLM 1 and 2 scans back.
* **New regional:** total GLM groups, regional GLM 2 scans back, cold −40/−60 area fraction, number of cells with GLM.

Lag features are filled only when the previous scan(s) are 12–18 min earlier. Nothing uses the future, LMA, or absolute position.
""")
code(r"""
REF_FEATURES = ['glm_count', 'glm_mean_area', 'glm_total_energy', 'glm_mean_energy', 'glm_mean_groups', 'glm_total_groups',
                'min_tb', 'mean_tb', 'cold40_frac', 'cold50_frac', 'cold60_frac', 'n_valid_px',
                'nb_glm_count', 'nb_min_tb', 'nb_cold50_frac', 'glm_count_lag1', 'cell_dist_km',
                'reg_glm_count', 'reg_glm_count_lag1', 'reg_dglm_dt', 'reg_min_tb', 'reg_cold50_frac']
NEW_FEATURES = ['nb5_glm_count', 'nb7_glm_count', 'nb3_groups', 'nb3_area_mean', 'nb5_min_tb', 'nb3_mean_tb',
                'nb5_cold40_frac', 'nb5_cold60_frac',
                'd_min_tb', 'd_mean_tb', 'd_cold40', 'd_cold60', 'd_nb3_min_tb',
                'nb3_glm_lag1', 'nb3_glm_lag2', 'glm_lag2',
                'reg_groups', 'reg_cold40_frac', 'reg_ncell_glm', 'reg_cold60_frac', 'reg_glm_lag2']
NUEVO_FEATURES = REF_FEATURES + NEW_FEATURES

n = len(df)
dt_prev = df.datetime.diff().dt.total_seconds().div(60).to_numpy()
lag_ok = (dt_prev >= 12) & (dt_prev <= 18)
lag2_ok = lag_ok & np.r_[False, lag_ok[:-1]]

def safe_div(a, b): return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b > 0)

def build_cells(cell_km):
    F = int(round(cell_km / BASE_CELL_KM)); NC = NB // F
    def csum(a): return a.reshape(n, NC, F, NC, F).sum(axis=(2, 4))
    def cmin(a): return np.fmin.reduce(a.reshape(n, NC, F, NC, F), axis=(2, 4))
    def nbk(a, op, fill, k):
        r = k // 2
        p = np.pad(a, ((0, 0), (r, r), (r, r)), constant_values=fill)
        out = None
        for dy in range(k):
            for dx in range(k):
                v = p[:, dy:dy + NC, dx:dx + NC]
                out = v if out is None else op(out, v)
        return out
    def lag(a, k=1):
        o = np.full(a.shape, np.nan); o[k:] = a[:-k]
        o[~(lag_ok if k == 1 else lag2_ok)] = np.nan
        return o

    cnt = csum(glm_g['count']); nv = csum(base['n_valid']).astype(float)
    G = {'glm_count': cnt}
    for out_name, col, kind in [('glm_mean_area', 'flash_area', 'mean'), ('glm_total_energy', 'flash_energy', 'sum'),
                                ('glm_mean_energy', 'flash_energy', 'mean'), ('glm_mean_groups', 'n_groups_flash', 'mean'),
                                ('glm_total_groups', 'n_groups_flash', 'sum')]:
        s = csum(glm_g[col + '_sum'])
        G[out_name] = s if kind == 'sum' else np.where(cnt > 0, safe_div(s, csum(glm_g[col + '_n'])), 0.0)
    mintb = cmin(base['min_tb']); meantb = safe_div(csum(base['sum_tb'].astype(np.float64)), nv)
    ncold = {c: csum(base[f'n_le_{c}']).astype(float) for c in (40, 50, 60)}
    G['min_tb'], G['mean_tb'] = mintb, meantb
    for c in (40, 50, 60):
        G[f'cold{c}_frac'] = safe_div(ncold[c], nv)
    G['n_valid_px'] = nv
    nb3c = nbk(cnt, np.add, 0.0, 3); nv3 = nbk(nv, np.add, 0.0, 3); nv5 = nbk(nv, np.add, 0.0, 5)
    nb3min = nbk(mintb, np.fmin, np.nan, 3)
    G['nb_glm_count'], G['nb_min_tb'] = nb3c, nb3min
    G['nb_cold50_frac'] = safe_div(nbk(ncold[50], np.add, 0.0, 3), nv3)
    G['glm_count_lag1'] = lag(cnt)
    # --- new spatial ---
    G['nb5_glm_count'] = nbk(cnt, np.add, 0.0, 5)
    G['nb7_glm_count'] = nbk(cnt, np.add, 0.0, 7)
    G['nb3_groups'] = nbk(csum(glm_g['n_groups_flash_sum']), np.add, 0.0, 3)
    G['nb3_area_mean'] = safe_div(nbk(csum(glm_g['flash_area_sum']), np.add, 0.0, 3), nb3c)
    G['nb5_min_tb'] = nbk(mintb, np.fmin, np.nan, 5)
    G['nb3_mean_tb'] = safe_div(nbk(csum(base['sum_tb'].astype(np.float64)), np.add, 0.0, 3), nv3)
    for c in (40, 60):
        G[f'nb5_cold{c}_frac'] = safe_div(nbk(ncold[c], np.add, 0.0, 5), nv5)
    # --- new ABI time features ---
    G['d_min_tb'] = mintb - lag(mintb); G['d_mean_tb'] = meantb - lag(meantb)
    G['d_cold40'] = G['cold40_frac'] - lag(G['cold40_frac']); G['d_cold60'] = G['cold60_frac'] - lag(G['cold60_frac'])
    G['d_nb3_min_tb'] = nb3min - lag(nb3min)
    # --- new GLM history ---
    G['nb3_glm_lag1'] = lag(nb3c); G['nb3_glm_lag2'] = lag(nb3c, 2); G['glm_lag2'] = lag(cnt, 2)

    centers = -RADIUS_KM + (np.arange(NC) + 0.5) * cell_km
    dist_all = np.hypot(*np.meshgrid(centers, centers, indexing='ij')).ravel()
    cell_mask = dist_all <= RADIUS_KM + cell_km * np.sqrt(2) / 2     # every cell that can hold an in-circle flash
    ncell = int(cell_mask.sum())
    def flat(a): return a.reshape(n, NC * NC)[:, cell_mask].ravel().astype(np.float32)
    out = pd.DataFrame({k: flat(v) for k, v in G.items()})
    out['cell_dist_km'] = np.tile(dist_all[cell_mask], n).astype(np.float32)

    regc = df.glm_count.to_numpy(float)
    reg = {'reg_glm_count': regc, 'reg_glm_count_lag1': df.glm_count_lag1.to_numpy(float),
           'reg_dglm_dt': df.dglm_dt.to_numpy(float), 'reg_min_tb': df.domain_min_tb.to_numpy(float),
           'reg_cold50_frac': df.reg_cold50_frac.to_numpy(float),
           'reg_groups': csum(glm_g['n_groups_flash_sum']).sum(axis=(1, 2)),
           'reg_cold40_frac': ncold[40].sum(axis=(1, 2)) / nv.sum(axis=(1, 2)),
           'reg_cold60_frac': ncold[60].sum(axis=(1, 2)) / nv.sum(axis=(1, 2)),
           'reg_ncell_glm': (cnt > 0).sum(axis=(1, 2)).astype(float),
           'reg_glm_lag2': lag(regc[:, None, None], 2)[:, 0, 0]}
    for k, v in reg.items():
        out[k] = np.repeat(np.asarray(v, float), ncell).astype(np.float32)
    out['lma_count'] = flat(csum(lma_g['count']))
    assert int(out.lma_count.sum()) == int(df.lma_count.sum())
    grid = dict(NC=NC, cell_mask=cell_mask, ncell=ncell, win=np.repeat(np.arange(n), ncell))
    return out[NUEVO_FEATURES + ['lma_count']], grid

GRIDS = {}
for ck in sorted({*SCALES_KM, REF_CELL_KM}):
    GRIDS[ck] = build_cells(ck)
    print(f'{ck:g} km: {GRIDS[ck][1]["ncell"]} cells x {n} windows = {len(GRIDS[ck][0]):,} rows | {len(NUEVO_FEATURES)} features')
""")

md("""
## Out‑of‑fold predictions: reference vs NUEVO

Same purged, storm‑grouped outer folds as the earlier notebooks. All cells of a window go to the same side, so a storm is never split between train and validation. The regional estimate of a member is the sum of its cell predictions; NUEVO is the mean of the 15 members (3 scales × 5 seeds).
""")
code(r"""
def purged_splits(frame, n_splits):
    ns = pd.DatetimeIndex(frame.datetime).asi8
    tol = pd.Timedelta(minutes=PURGE_MINUTES).value
    for train, valid in GroupKFold(n_splits=n_splits).split(frame, groups=frame.cv_group):
        held = np.sort(ns[valid])
        pos = np.searchsorted(held, ns[train])
        left = held[np.clip(pos - 1, 0, len(held) - 1)]
        right = held[np.clip(pos, 0, len(held) - 1)]
        dist = np.minimum(np.abs(ns[train] - left), np.abs(ns[train] - right))
        yield train[dist > tol], valid
SPLITS = list(purged_splits(df, OUTER_FOLDS))
fold_of_window = np.full(n, -1)
for k, (tr, va) in enumerate(SPLITS, 1):
    fold_of_window[va] = k
    print(f'fold {k}: {len(tr)} train / {len(va)} validation windows')
assert (fold_of_window > 0).all()

def oof_cells(cells, grid, features, params):
    win = grid['win']; X = cells[features]; yc = cells.lma_count.to_numpy(float)
    pred = np.zeros(len(cells))
    for tr, va in SPLITS:
        in_tr, in_va = np.zeros(n, bool), np.zeros(n, bool)
        in_tr[tr], in_va[va] = True, True
        model = lgb.LGBMRegressor(**params).fit(X[in_tr[win]], yc[in_tr[win]])
        pred[in_va[win]] = model.predict(X[in_va[win]])
    return pred

t0 = time.time()
oof = df[['datetime', 'cv_group', 'event_id', 'satellite_active', 'glm_count', 'lma_count']].copy()
oof['fold'] = fold_of_window
ref_cells, ref_grid = GRIDS[REF_CELL_KM]
oof['reference'] = np.bincount(ref_grid['win'], weights=oof_cells(ref_cells, ref_grid, REF_FEATURES, REF_PARAMS), minlength=n)
print(f'reference done ({time.time() - t0:.0f} s)')

member_regional, cell_pred_mean = {}, {}
for ck in SCALES_KM:
    cells, grid = GRIDS[ck]
    preds = []
    for seed in SEEDS:
        p = oof_cells(cells, grid, NUEVO_FEATURES, {**NUEVO_PARAMS, 'random_state': seed})
        preds.append(p)
        member_regional[(ck, seed)] = np.bincount(grid['win'], weights=p, minlength=n)
    cell_pred_mean[ck] = np.mean(preds, axis=0)       # seed-bagged cell map at this scale
    oof[f'nuevo_{ck:g}km'] = np.bincount(grid['win'], weights=cell_pred_mean[ck], minlength=n)
    print(f'{ck:g} km: {len(SEEDS)} seeds done ({time.time() - t0:.0f} s)')
oof['nuevo'] = oof[[f'nuevo_{ck:g}km' for ck in SCALES_KM]].mean(axis=1)
oof.to_csv(OUT_DIR / 'oof_predictions_regional.csv', index=False)
""")

md("""
## Skill of the regional estimate (counts per 15‑min window)
""")
code(r"""
MODELS = {'reference': f'Reference gridded Tweedie ({REF_CELL_KM:g} km)',
          **{f'nuevo_{ck:g}km': f'NUEVO {ck:g} km only (seed bag)' for ck in SCALES_KM},
          'nuevo': 'NUEVO ensemble (5/10/20 km)'}
LMA_GLM_RATIO = oof.lma_count.sum() / oof.glm_count.sum()
oof['glm_scaled'] = oof.glm_count * LMA_GLM_RATIO
MODELS_ALL = {'glm_scaled': f'GLM x {LMA_GLM_RATIO:.2f} (naive, ratio fit on all data)', **MODELS}

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {'MAE': mean_absolute_error(y, p), 'RMSE': np.sqrt(mean_squared_error(y, p)),
            'R2': r2_score(y, p), 'bias(pred-true)': np.mean(p - y), 'sum pred / sum obs': p.sum() / y.sum()}
rows = []
for subset, mask in [('all windows', np.ones(n, bool)), ('satellite_active', oof.satellite_active.to_numpy()),
                     ('LMA >= 100 / window', oof.lma_count.to_numpy() >= 100)]:
    for col, label in MODELS_ALL.items():
        rows.append({'subset': subset, 'model': label, 'n': int(mask.sum()), **metrics(oof.lma_count[mask], oof[col][mask])})
summary = pd.DataFrame(rows)
display(summary.round(3))
summary.to_csv(OUT_DIR / 'model_summary.csv', index=False)

single = [metrics(oof.lma_count, r)['RMSE'] for r in member_regional.values()]
print(f'Single-seed, single-scale members: RMSE from {min(single):.0f} to {max(single):.0f} (median {np.median(single):.0f}); '
      f'the ensemble gets {metrics(oof.lma_count, oof.nuevo)["RMSE"]:.0f}')
""")

md("""
### Is the gain robust? Bootstrap over storm groups

Windows within one CV group (one convective day, or days joined by an event) are not independent, so the groups are resampled. An RMSE‑difference interval that is entirely below 0 means NUEVO is better.
""")
code(r"""
rng = np.random.default_rng(0)
groups = oof.cv_group.to_numpy(); ug = np.unique(groups)
idx_of = {g: np.flatnonzero(groups == g) for g in ug}
yv, pr, pn = oof.lma_count.to_numpy(float), oof.reference.to_numpy(), oof.nuevo.to_numpy()
diffs, ratios = [], []
for _ in range(2000):
    ii = np.concatenate([idx_of[g] for g in rng.choice(ug, len(ug))])
    diffs.append(np.sqrt(np.mean((pn[ii] - yv[ii]) ** 2)) - np.sqrt(np.mean((pr[ii] - yv[ii]) ** 2)))
    ratios.append(pn[ii].sum() / yv[ii].sum())
print(f'RMSE(NUEVO) - RMSE(reference): {np.mean(diffs):.0f}  95% CI [{np.percentile(diffs, 2.5):.0f}, {np.percentile(diffs, 97.5):.0f}]')
print(f'NUEVO sum pred / sum obs: 95% CI [{np.percentile(ratios, 2.5):.2f}, {np.percentile(ratios, 97.5):.2f}]')
print(f'NUEVO better in {np.mean(np.array(diffs) < 0) * 100:.1f}% of resamples')

per_group = (oof.assign(e_ref=(oof.reference - oof.lma_count) ** 2, e_new=(oof.nuevo - oof.lma_count) ** 2)
             .groupby('cv_group').agg(lma_total=('lma_count', 'sum'), glm_total=('glm_count', 'sum'),
                                      nuevo_total=('nuevo', 'sum'), sse_reference=('e_ref', 'sum'), sse_nuevo=('e_new', 'sum')))
per_group['nuevo/lma'] = per_group.nuevo_total / per_group.lma_total
per_group['share of NUEVO SSE %'] = 100 * per_group.sse_nuevo / per_group.sse_nuevo.sum()
print('\nStorm groups with the largest NUEVO error:')
display(per_group.sort_values('sse_nuevo', ascending=False).head(10).round(2))
""")

md("""
### Observed vs predicted
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
lim = max(oof.lma_count.max(), oof[['reference', 'nuevo']].max().max()) * 1.05
for ax, col in zip(axes, ['reference', 'nuevo']):
    r = metrics(oof.lma_count, oof[col])
    ax.scatter(oof.lma_count, oof[col], s=8, alpha=0.4, c=oof.fold, cmap='tab10')
    ax.plot([0, lim], [0, lim], color='k', lw=0.8)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel='LMA flashes / 15 min', ylabel='predicted (OOF)',
           title=f'{MODELS[col]}\nRMSE {r["RMSE"]:.0f} | R² {r["R2"]:.3f}')
    ax.grid(alpha=0.3)
plt.tight_layout(); plt.show(); plt.close(fig)
""")

md("""
## Flash‑rate evolution for every satellite event
LMA vs NUEVO vs the reference model vs raw GLM, in flashes/min (15‑min window counts / 15).
""")
code(r"""
STYLE = {'nuevo': dict(color='#2ca02c', lw=2.2, linestyle='-', marker='s', markersize=4),
         'reference': dict(color='#1f77b4', lw=1.4, linestyle='--', marker='^', markersize=3)}
PLOT = {'nuevo': MODELS['nuevo'], 'reference': MODELS['reference']}
events = oof.dropna(subset=['event_id']).groupby('event_id')['datetime'].agg(['min', 'max']).sort_values('min')
if SAVE_EVENT_PNG:
    (OUT_DIR / 'storm_event_plots').mkdir(parents=True, exist_ok=True)
for k, (event_id, event) in enumerate(events.iterrows(), 1):
    part = oof.loc[oof.datetime.between(event['min'], event['max'])]
    rates = part.set_index('datetime')[['lma_count', 'glm_count', *PLOT]].div(15.0)
    gaps = rates.index.to_series().diff() > pd.Timedelta(minutes=18)      # break lines across missing scans
    rates = rates.reindex(rates.index.union(rates.index[gaps] - pd.Timedelta(seconds=1))).sort_index()
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.plot(rates.index, rates['lma_count'], label='LMA (truth)', color='#ff7f0e', lw=2.5, marker='o', markersize=4)
    for col, label in PLOT.items():
        ax.plot(rates.index, rates[col], label=f'{label}, OOF', **STYLE[col])
    ax.plot(rates.index, rates['glm_count'], label='Raw GLM', color='gray', lw=1.3, linestyle=':')
    same_day = event['min'].date() == event['max'].date()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M' if same_day else '%d %b\n%H:%M', tz=timezone.utc))
    e = metrics(part.lma_count, part.nuevo); er = metrics(part.lma_count, part.reference)
    ax.set_title(f"Event {int(event_id)}: {event['min']:%Y-%m-%d %H:%M} to {event['max']:%Y-%m-%d %H:%M} UTC  ·  "
                 f"RMSE NUEVO {e['RMSE']:.0f} vs reference {er['RMSE']:.0f} (counts/window)")
    ax.set_xlabel('Time (UTC)'); ax.set_ylabel('flashes / min'); ax.set_ylim(bottom=0)
    ax.legend(loc='upper left', fontsize=8); ax.grid(alpha=0.4)
    if len(part) == 1:
        ax.set_xlim(event['min'] - HALF_WINDOW, event['max'] + HALF_WINDOW)
    plt.tight_layout()
    if SAVE_EVENT_PNG:
        fig.savefig(OUT_DIR / 'storm_event_plots' / f'storm_event_{k:03d}.png', dpi=150, bbox_inches='tight')
    plt.show(); plt.close(fig)
""")

md("""
## Where does the lightning go? Cell maps (10 km member) for the busiest windows
""")
code(r"""
MAP_KM = 10.0 if 10.0 in SCALES_KM else SCALES_KM[0]
cells_m, grid_m = GRIDS[MAP_KM]
NCm, ncm = grid_m['NC'], grid_m['ncell']
Y = cells_m.lma_count.to_numpy(float).reshape(n, ncm)
Pm = cell_pred_mean[MAP_KM].reshape(n, ncm)
Gl = cells_m.glm_count.to_numpy(float).reshape(n, ncm)
def row_corr(a, b):
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.divide((a * b).sum(1), den, out=np.full(len(a), np.nan), where=den > 0)
busy = oof.lma_count.to_numpy() >= 100
print(f'Spatial correlation with the LMA map, {int(busy.sum())} windows with >= 100 LMA flashes (median): '
      f'NUEVO {np.nanmedian(row_corr(Y[busy], Pm[busy])):.2f} | raw GLM {np.nanmedian(row_corr(Y[busy], Gl[busy])):.2f}')
def to_grid(mat, w):
    g = np.full(NCm * NCm, np.nan); g[grid_m['cell_mask']] = mat[w]
    return g.reshape(NCm, NCm)
extent = [-RADIUS_KM, RADIUS_KM, -RADIUS_KM, RADIUS_KM]
for w in np.argsort(-oof.lma_count.to_numpy())[:4]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    vmax = np.nanmax([Y[w].max(), Pm[w].max()])
    for ax, (title, mat) in zip(axes, [('LMA observed', Y), ('NUEVO prediction (OOF)', Pm), ('GLM flash count', Gl)]):
        im = ax.imshow(to_grid(mat, w), origin='lower', extent=extent, cmap='magma_r', vmin=0,
                       vmax=None if mat is Gl else vmax)
        ax.set_title(f'{title}  (total {np.nansum(mat[w]):.0f})')
        ax.set_xlabel('East of centre (km)'); ax.set_ylabel('North of centre (km)')
        ax.add_patch(plt.Circle((0, 0), RADIUS_KM, fill=False, color='gray', lw=0.8))
        fig.colorbar(im, ax=ax, label='flashes / cell / 15 min', shrink=0.85)
    fig.suptitle(f'{oof.datetime[w]:%Y-%m-%d %H:%M} UTC  ·  {MAP_KM:g} km cells')
    plt.tight_layout(); plt.show(); plt.close(fig)
""")

md("""
## Final models on all windows, and feature importance

The CV above estimates skill. To use the model on new GLM/ABI data, fit each member on all windows. The models are saved to `results_nuevo/models/`. To predict, build the same features, predict each cell with each model, sum the cells, average the seeds within a scale, then average the scales.
""")
code(r"""
if FIT_FINAL_MODELS:
    (OUT_DIR / 'models').mkdir(parents=True, exist_ok=True)
    gain = []
    for ck in SCALES_KM:
        cells, grid = GRIDS[ck]
        for seed in SEEDS:
            m = lgb.LGBMRegressor(**{**NUEVO_PARAMS, 'random_state': seed}).fit(cells[NUEVO_FEATURES], cells.lma_count)
            m.booster_.save_model(str(OUT_DIR / 'models' / f'nuevo_{ck:g}km_seed{seed}.txt'))
            gain.append(pd.Series(m.booster_.feature_importance('gain'), index=NUEVO_FEATURES, name=f'{ck:g}_{seed}'))
    imp = pd.concat(gain, axis=1).mean(axis=1)
    imp = (100 * imp / imp.sum()).sort_values()
    json.dump({'features': NUEVO_FEATURES, 'scales_km': list(SCALES_KM), 'seeds': list(SEEDS),
               'params': NUEVO_PARAMS, 'center': [CENTER_LAT, CENTER_LON], 'radius_km': RADIUS_KM,
               'half_window_min': HALF_WINDOW.total_seconds() / 60}, open(OUT_DIR / 'models' / 'config.json', 'w'), indent=2)
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(imp.index, imp.values, color=['#2ca02c' if f in NEW_FEATURES else '#1f77b4' for f in imp.index])
    ax.set_xlabel('share of total gain (%) · green = new in NUEVO, blue = reference features')
    ax.set_title('Feature importance, mean over all final models'); ax.grid(axis='x', alpha=0.3)
    plt.tight_layout(); plt.show(); plt.close(fig)
    print('Saved', len(gain), 'models to', OUT_DIR / 'models')
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, '/home/ejabad/NUEVO.ipynb')
print('written')

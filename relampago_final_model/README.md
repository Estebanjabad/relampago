# RELAMPAGO final model: LMA flash rate from GOES-16 GLM + ABI

Estimates the total lightning flash rate seen by the Córdoba LMA (Lightning Mapping Array, RELAMPAGO field campaign)
within 100 km of its centre, minute by minute, from GOES-16 satellite data only: the GLM lightning mapper and the ABI
imager. Period: 4 Dec 2018 – 15 Apr 2019; 60,390 minutes; 1.47 million LMA flashes; 0.37 million GLM flashes.

## Folder

| Path | What it is |
|---|---|
| `final_model.py` | **The model.** Trains and predicts with leave-one-storm-out cross-validation, prints the scores. Runs as is. |
| `metrics.py` | Cross-validation splits and scores (copied from the project library). |
| `pipeline.py`, `relampago/` | **From the raw archive files**: download, build the tables, cross-validate, train, predict any day (see below). |
| `config/` | Thesis day list and LMA outage periods used by `pipeline.py`. |
| `tools/check_against_thesis.py` | Compares tables built by `pipeline.py` with `data/`. |
| `tools/goes19/` | GOES-16 vs GOES-19 comparison and the fit of the GOES-19 correction (see GOES-19 section). |
| `data/objects.parquet` | One row per (minute, storm object): target LMA count and the 50 input features. 287,205 rows. |
| `data/minutes.parquet` | One row per minute: regional LMA and GLM counts, storm group, ABI availability. |
| `data/feature_list.csv` | The 50 features, and which 38 the GLM-only model uses. |
| `data/abi_scan_times.parquet` | ABI scan times (used by the 15-min scores). |
| `data/lma_unreliable_periods_paper.csv` | LMA periods checked for outages; the 6 marked `unreliable` are removed from `data/`. |
| `predictions/reference_predictions.parquet` | The project's final predictions; `final_model.py` checks it reproduces them. |
| `pipeline_source/` | The upstream code that built `data/` from raw GLM, LMA and ABI files. For reading; it does not run here (it needs the raw GLM, LMA and ABI files). |

## Running it

```
pip install -r requirements.txt
python final_model.py
```

About 6 minutes with 16 cores (set `n_jobs` in `GBM`/`BGP` to your core count). Tested with Python 3.13,
lightgbm 4.7.0, pandas 2.3.3, numpy 2.3.5, pyarrow 22.0.0. A different LightGBM version or core count can change the
predictions in the last decimals.

## How the model works

1. **Storm objects.** Every minute, the GLM flashes of the last 10 minutes are grouped: flashes within 6 km of each
   other belong to the same cluster (chains of flashes, so an object can be larger than 6 km). Clusters are tracked from minute to minute (a cluster inherits the id of the
   previous-minute cluster it shares most flashes with), so each object has an age and a history. Only past data is
   used.
2. **Target.** Each LMA flash is assigned to the object with the nearest GLM flash within 15 km. The target is LMA
   flashes per object per minute. LMA flashes with no object nearby (under 1%) are "background".
3. **Two LightGBM Tweedie regressions, averaged.**
   - *Offset model:* starts from `k × GLM rate` (k = LMA/GLM ratio of the training storms, ≈ 4) and learns a
     multiplicative correction.
   - *Plain model:* learns the count directly.
4. **Background model:** a small Tweedie model from the regional 10-min GLM count alone.
5. **Regional rate** = sum over objects + background.
6. **ABI availability:** minutes with an ABI scan ≤ 20 min old use the 50-feature model; others (0.3%) a 38-feature
   GLM-only model.
7. **Validation:** leave-one-storm-group-out. A storm group is a convective day (15–15 UTC, joined when a storm crosses
   15 UTC). Each group is predicted by models trained on the other groups, with a 60-min buffer. All scores are out of
   sample.

## Data decisions worth knowing

- **LMA dropouts.** Six periods where the LMA was not recording properly while GLM saw lightning (marked `unreliable`
  in `data/lma_unreliable_periods_paper.csv`) are removed. Periods marked `suspect` are kept.
- **LMA network size is an input.** The number of stations listed in each 10-min LMA L2 file header
  (`net_nst_1h`) and its daily median (`net_nst_day`). The header count is used rather than a count inferred from
  the flashes, because the inferred count rises with lightning activity and would leak the target.
- **Edge.** The target counts LMA flashes ≤ 100 km. GLM objects are built from flashes ≤ 115 km so storms crossing
  the edge are seen whole; `in100_frac` and the distance features tell the model how much of a storm is inside.
- **Tag `paper`.** All of the above is the project's "paper" configuration.
- **Object size: 6 km.** The thesis used 12 km. At 12 km, chains of flashes merged big storms into one blob (85% of a
  minute's LMA flashes in the largest object); 6 km splits them into cells and is clearly better (log error 0.378 vs
  0.389, better in 99% of storm resamples; rise correlation 0.62 vs 0.56). 4 km is worse (0.395: storms break into
  fragments), and adding features of the 12-km system each 6-km cell belongs to gave nothing (0.379).

## The 50 features

Logs are `log(1 + x)`. "Last 10 min" = the object's GLM flashes in its 10-min window.

**GLM rate and history (11).** `log_glm_1m`, `log_glm_2m`, `log_glm_10m` (flashes inside 100 km in the last 1, 2,
10 min), `log_glm_10m_all` (including 100–115 km), `log_glm_10m_lag10/lag20` (10-min count 10 and 20 min ago),
`trend_5v5`, `trend_10v10` (growth vs the previous 5 / 10 min), `age_min`, `log_peak_1m_sofar`, `log_glm_total_sofar`.

**GLM flash type (6).** `geo_area`, `mean_area` (geometric / arithmetic mean flash area), `small_frac` (share
< 150 km²), `groups_pf` (optical pulses per flash), `log_energy_pf` (optical energy per flash), `dur_pf` (duration).
Small, short, dim flashes come from vigorous cores, where the LMA counts many flashes per GLM flash.

**Geometry (5).** `spread_km` (object size), `min_dist`, `mean_dist`, `centroid_dist` (distance from the LMA centre),
`in100_frac`. LMA detection of small flashes drops with range, so the LMA/GLM ratio falls from ~6 near the centre to
~3 at 80–100 km.

**GLM pixel detail (14),** from the GLM L2 events (~8 km pixels), last 5 min unless marked: `log_fed_max_5m` (most
flashes lighting one pixel: core intensity), `log_fed_pix_5m` (lit pixels), `log_fed_pix3_5m` (pixels with ≥ 3
flashes), `log_minfa_5m`, `log_p10fa_5m` (smallest / 10th-percentile flash area), `log_events_pf_5m`,
`log_pix_pf_5m` (lit pixel-frames and pixels per flash), `log_toe_pf_5m`, `log_toe_5m` (optical energy per flash and
total), `log_fed_max_2m`, `log_minfa_2m` (last 2 min), `d_fed_max`, `d_minfa`, `d_toe` (change vs 5–10 min ago).

**LMA network (2).** `net_nst_1h`, `net_nst_day` (see above).

**ABI cloud top (12),** over the object's footprint (5-km cells within 10–40 km of its centre), latest scan ≤ 20 min
old; "cold" = colder than −40 °C (ice tops):
- `fpx_d0713`: 3.9 µm − 10.3 µm over cold pixels. At night both bands see only emitted heat, so ≈ 3 K. By day
  3.9 µm also receives reflected sunlight (≈ 25–31 K); small ice crystals from strong updrafts reflect more. It acts
  as a day/night switch (GLM detects fewer flashes by day) and an updraft indicator.
- `fpx_max_wvir`: maximum of 6.2 µm − 10.3 µm. Above about −2 K the top has reached the tropopause (overshooting top,
  strongest updraft). `fpx_ot2_px`, `fpx_ot2_frac`: number and share of such pixels. `fpx_d_max_wvir`: change since
  the previous scan.
- `fpx_min_c08`: coldest 6.2 µm temperature (height of the highest top).
- `fpx_d1114`: 8.4 − 11.2 µm (ice particle type / size). `fpx_d1315`: 10.3 − 12.3 µm (≈ 0 for thick tops, larger for
  thin anvil cirrus).
- `x_d0713`, `x_d1315`, `x_max_wvir`, `x_log_ot2_px`: the same over the whole 100-km region.

**Removed after ablation** (no measurable gain): regional context (number of objects, a storm's share of regional
GLM), solar zenith angle (the 3.9 µm difference carries the day/night information), and plain 10.3 µm cloud-top
temperature features. A compact version keeping one feature per group of near-duplicates (31 features) was 0.010
worse in log error, so all 50 are kept.

## Scores (out of sample, minutes with ABI)

| | Final model | Baseline: GLM × k |
|---|---|---|
| Log error, 10-min blocks with ≥ 10 LMA flashes/min (selected on the truth; flatters the result, see below) | 0.378 | 0.667 |
| Log error, 10-min blocks with ≥ 10 **GLM** flashes (selection known at prediction time) | **0.288** | 0.618 |
| … of which storm-level offset / within-storm variation | 0.213 / 0.313 | 0.431 / 0.509 |
| R², 15-min windows | **0.935** | 0.779 |
| RMSE, 15-min windows (flashes) | **314** | 581 |
| Correlation of 10-min changes (rises and falls) | 0.623 | 0.591 |
| Storm totals, median \|log(model/LMA)\| | 0.115 | — |

**Which number to quote.** Blocks chosen by LMA flashes use the answer to choose what is scored, so they flatter the model. The prediction-valid figure selects blocks by GLM flashes (known when predicting): 0.288 for the model, 0.618 for GLM × k. The model's advantage over GLM × k holds on every selection (+0.25 to +0.33). The 0.378 is also the best of the iterations scored on the same cross-validation, so it is optimistic; the only untouched test is the Houston transfer (see `fresh_look` notes: frozen model 0.406 vs GLM × k 0.413 on Houston).

Log error 0.378 means a typical 10-min block is off by a factor of about e^0.38 ≈ 1.46. (With the thesis' 12-km
objects: 0.389, R² 0.922, rise correlation 0.562.)
The GLM × k baseline uses one LMA/GLM ratio estimated on the training storms.

## Known weak spots

- **11 Dec 2018:** GLM detected about 7% of the LMA flashes (normally ~50%), so the model reaches only ~40% of the LMA
  total. It is a small storm (~2,500 LMA flashes); excluding it would improve the log error to 0.342, but it is kept.
- **8 Jan and 31 Mar 2019:** underestimated. On 8 Jan the flashes were low (~8 km) under a deep echo, ~75 km out. On
  31 Mar the LMA/GLM ratio rose to 5–7 as the storm moved outward; the cause is unresolved.
- **Anomalous-charge storms** (Medina et al. 2021, Lang 2023: low flashes, low GLM detection): the model gets 0.75–0.94
  of the LMA count in the cases named in those papers.

## From the raw archive files (`pipeline.py`)

```
pip install -r requirements.txt
python pipeline.py download  [--days ...]   # GLM + ABI from NOAA's AWS archive (no account), LMA from NASA GHRC
python pipeline.py build     [--days ...]   # raw files -> work/tables/train/{minutes,objects}.parquet
python pipeline.py cv                       # leave-one-storm-group-out scores, as above
python pipeline.py train                    # fit on all built days -> work/models/final_model.joblib
python pipeline.py train --tables package   # or: fit on the thesis tables in data/ (10 s, no download)
python pipeline.py predict --days 2026-11-13 2026-11-14 --no-lma   # estimates for any days -> work/predictions/
```

- **Days:** dates, ranges (`2019-01-01:2019-01-31`) or a CSV with a `day` column; default the 42 thesis days
  (`config/days_thesis.csv`). Everything goes under `./work` (or `$RELAMPAGO_WORK`). Files you already have can be
  used in place: `RELAMPAGO_RAW_GLM`, `RELAMPAGO_RAW_LMA`, `RELAMPAGO_RAW_ABI` point the raw folders elsewhere.
- **LMA** (only for training and scoring): `RELAMP_LMA_<YYYYMMDD>_level2.tar.gz` from GHRC (dataset `relampagolma`,
  doi 10.5067/RELAMPAGO/LMA/DATA101); needs a free NASA Earthdata login in `~/.netrc`
  (`machine urs.earthdata.nasa.gov login <user> password <password>`). The thesis' LMA outage periods are in
  `config/lma_unreliable_periods.csv`; for other periods `build --detect-outages` applies the same rule (LMA silent
  > 10 min while GLM has ≥ 30 flashes).
- **GLM:** the 20-s L2 LCFA files, read in memory; flashes ≤ 150 km are kept with their groups and events (one
  parquet per hour). **ABI:** only the window around Córdoba of each full-disk scan is read (HTTP range requests):
  10.3 µm from L1b radiances before 1 Feb 2019 and from L2 CMIP after (as the thesis' ABI file), bands 7, 8, 11, 14,
  15 from L1b; resampled to the thesis grid, parallax-corrected, summarised per 5-km cell. The pixels are not kept.
- **`predict --no-lma`:** for days without LMA. The LMA network inputs are set to the full network (10 stations),
  so the estimate is what a complete Córdoba LMA would have counted. Caveat: in the training data the station count averages 8.6
  (sd 1.3), so 10 is at the top of the range the model learned from. This mode is not validated; treat its output as less reliable.
- **Satellite:** GOES-16 until 7 Apr 2025 15 UTC, GOES-19 after (same position, chosen automatically; GOES-19
  flashes are corrected to the GOES-16 scale, see the next section).
- **Time:** downloading one storm day (GLM + ABI) takes about 4 minutes with 32 workers; building its tables
  seconds. The 42 thesis days: about 1 hour for GLM and 1 hour for ABI.

**Checked against the thesis.** Rebuilt from the archive files, 14 Dec 2018 and 7–8 Jan 2019 give the same 4,291
minutes and 4,289 storm objects as `data/` (12-km objects, as in the thesis): LMA, GLM and ABI availability identical in every minute, the LMA
target identical in every object, GLM features identical; LMA flashes identical to the thesis' (1,473,936 on the 42
days) and the station counts too. ABI features differ slightly (the nearest-neighbour resampling breaks ties
differently in ~21 of 160,000 pixels per scan). Effect on the estimates, with the model trained without these storms:
14 Dec total 154,935 vs 155,053 from `data/` (LMA 160,809); 10-min log error 0.4583 vs 0.4582; 10-min blocks differ
by 0.06% (median), 3% at most. On the GLM archive the pipeline also recovers 426 flashes (0.09%) from 20-s files
the thesis' GLM table was missing.

## GOES-19 (data after 7 April 2025)

**Status: not validated against ground truth.** There is no LMA after 2019, so GOES-19 estimates can only be checked against GOES-16 on the same flashes. The estimate for 13 Nov 2026 quoted below is a model output, not a measurement.

GOES-16 was replaced by GOES-19 as GOES-East on 7 April 2025, at the same position (75.2° W) and with the same
products, so recent days are read from GOES-19 automatically. The model was trained on GOES-16, and GOES-19's GLM is
a more sensitive instrument (NOAA's full-validation review, March 2026: detection 82–92%, the best of the series).

**Measured on the same flashes** (1–6 April 2025, both satellites at 75.2° W, 131,641 flashes seen by both over
Argentina, Paraguay, Uruguay and southern Brazil; `tools/goes19/`): GOES-19 reports 12% less energy, 25% larger area,
1.2× the groups, 1.4× the events and 1.3× the pixels per flash, and detects 10% more flashes (faint ones; the ratio is
stable hour to hour, 0.97–1.21). **No drift since:** monthly samples from October 2024 to November 2026 show the same
offsets in every month (the larger flashes of April–September are the cold season and recur in 2026).

**Correction** (`relampago/goes19.py`, on by default for GOES-19; `RELAMPAGO_G19_CORRECTION=0` turns it off): each
GOES-19 flash property is mapped quantile-to-quantile onto the GOES-16 scale, and faint flashes are thinned so that
the energy distribution matches GOES-16's. Fitted in `config/goes19_to_goes16.npz`.

**Test on a storm not used in the fit** (4–5 April 2025 in Brazil, 21.5° S 50.5° W, at Córdoba's viewing angle;
`RELAMPAGO_CENTER` and `RELAMPAGO_SATELLITE` run the satellite part anywhere): estimates from GOES-19 were ×1.11
those from GOES-16 without the correction and ×1.02 with it; rises and falls agree (correlation 0.91–0.94); a
block-to-block spread of ~0.17 (log) remains because each sensor detects a slightly different set of flashes.

**Caveats.** There is no LMA after 2019, so GOES-19 estimates are tied to the LMA only through GOES-16. The input
importance is real: without the energy and groups/events-per-flash inputs the model is 0.013 worse in log error, and
without any flash size, energy or pixel input 0.073 worse, so these inputs are corrected rather than dropped.
Example: on 13 Nov 2026 (a strong storm with unusually faint, small flashes, median 15 fJ vs ~36 fJ typical for
GOES-19 in November) the estimate is ~180,000 LMA flashes within 100 km (peak ~1,000/min); without the correction
~221,000.

## Pipeline source (`pipeline_source/`)

Raw data → `data/`, in order:

1. `RELAMPAGO_data_cleaning.ipynb` — cleans the GLM L2 flashes and LMA flashes → `data_clean/glm_clean.parquet`,
   `lma_clean.parquet`; LMA unreliable periods.
2. `abi_fill/merge_abi.py`, `models/extend_abi_cache.py` — ABI 10.3 µm brightness temperatures binned to 5-km cells
   (`abi_cell_cache.npz`, used for the scan times and ABI availability).
3. `abi_extra/fetch_channels.py`, `abi_extra/build_extra_cache.py` — ABI bands 7, 8, 11, 14, 15 → per-cell summaries
   (`abi_extra_cell_cache.npz`).
4. `models/phase0/lma_headers.py` — station lists from the LMA L2 file headers.
5. `relampago_lib.py` — minute table, storm groups, CV splits, metrics.
6. `relampago_objects.py` — storm objects, LMA assignment, object features.
7. `relampago_l2.py` — GLM pixel-level features.
8. `models/abi_extra_features.py`, `models/lma_network.py` — ABI and network features.
9. `models/it7_objects_l2.py` — builds the tables and contains the training code (`run()`); `models/ablate.py` runs
   it with the final settings:
   `RELAMPAGO_LINK_KM=6 python -P models/ablate.py simple5_link6 --tag paper_link6 --seeds 1 --bg-simple --drop regional,time_of_day,abi_c13`
10. `models/export_final_package.py` — writes `data/` for this folder.

`final_model.py` is the training part of steps 9 without the feature-building code, reading the tables from `data/`.
`pipeline.py` + `relampago/` is a runnable re-implementation of steps 1–10 from the archive files (next section).

## Model choice and uncertainty (`tools/baselines.py`, `tools/intervals.py`)

**Is LightGBM the right model?** The same recipe as above, with only the storm-object regression swapped. Everything
else is identical: offset + plain average, background model, inputs, leave-one-storm-group-out folds, scores.
The log-linear model and the network are written in PyTorch with a Poisson loss and stop early on held-out training
storms. The forest's offset variant fits y / offset, weighted by the offset. Differences come from a storm bootstrap
(95% range).

| Model | Log error | Storm / within | R² 15 min | RMSE 15 min | Rise corr | Storm totals | vs LightGBM |
|---|---|---|---|---|---|---|---|
| **LightGBM (final)** | **0.378** | 0.213 / 0.313 | **0.935** | **314** | **0.623** | 0.115 | — |
| Neural network (128, 64) | 0.385 | 0.226 / 0.312 | 0.932 | 323 | 0.606 | 0.145 | +0.008 [−0.011, +0.026] |
| Random forest | 0.385 | 0.222 / 0.314 | 0.914 | 361 | 0.600 | 0.112 | +0.006 [−0.049, +0.048] |
| Poisson log-linear | 0.415 | 0.246 / 0.334 | 0.910 | 371 | 0.548 | 0.176 | +0.037 [−0.015, +0.080] |
| GLM × k (one ratio) | 0.667 | 0.431 / 0.509 | 0.779 | 581 | 0.591 | 0.268 | +0.289 [+0.212, +0.357] |

What this shows:
- Learning the GLM → LMA translation is what matters: every model beats GLM × k by far.
- The flexible models (network, forest, LightGBM) are within noise of each other on log error. The data, not the
  algorithm, sets the limit, and about 40% of the error is a per-storm offset that the inputs cannot explain.
- LightGBM is best or tied on every score, and clearly better on the big storms (R², RMSE). It is also the fastest and
  needs no input scaling or gap filling.
- The linear model is clearly worse, especially at tracking changes: the interactions between inputs matter.

**Do we need the average of two models?** (`tools/single_models.py`, 6-km objects.) Each half scored alone:

| Model | Log error | R² 15 min | RMSE 15 min | Rise corr | Rise captured | Storm totals | vs average |
|---|---|---|---|---|---|---|---|
| Average (final) | 0.378 | 0.935 | 314 | 0.623 | 0.71 | 0.115 | — |
| Offset model alone | 0.379 | 0.933 | 319 | 0.594 | 0.71 | 0.107 | +0.001 [−0.008, +0.010] |
| Plain model alone | 0.386 | 0.924 | 341 | 0.593 | 0.65 | 0.129 | +0.008 [+0.000, +0.016] |

The offset model alone matches the average on flash-rate level. It tracks rises about as well as raw GLM does (0.594
vs 0.591), and the average adds +0.03 there: the two models' errors in changes partly cancel. A one-model version
(offset only) is a defensible simplification if tracking changes does not matter.

**Would more storms help?** (`tools/learning_curve.py`.) The offset model trained on a random share of each fold's
training storm groups (3 draws each): 25% (6 groups) 0.494, 50% 0.423, 75% 0.390, 100% (25 groups) 0.379. Still falling
but flattening; doubling the storms would plausibly give about 0.35, not a step change.

**Can the model be told it may be missing flashes?** (`tools/missing_hints.py`.) Five ABI cold-cloud hints per object
(cold area <= -50 and -60 C within 30 km, that area per GLM flash, coldest top, cold area 30 min earlier) added to both
halves: log error 0.378 -> 0.377 (-0.001 [-0.004, +0.003]), and the storms GLM misses do not move (12-11 x0.15,
01-08 x0.63 -> 0.65, 12-20 x0.68 -> 0.67, 02-22 x0.67). Those storms look ordinary or milder to ABI: less cold cloud
per GLM flash and warmer tops than the median storm day, so the hint points the wrong way for them.

**Can cloud depth above the flashes be estimated?** (`tools/object_extras.py`, `tools/flash_height.py`,
`tools/depth_input.py`.) The cloud depth above the flashes explains the storms GLM misses (storm-day Spearman with the
final model's miss: +0.44 using an ABI + ERA5 cloud-top height, +0.55 with radar tops). Stage 1 predicts the LMA flash
altitude per object (LOSO): GLM+ABI R2 0.33, + ERA5 freezing-level heights, cloud base, CAPE, shear 0.40; storm-day
rank correlation 0.68-0.76. But the predicted depth tracks the miss only weakly (+0.25 GLM+ABI, +0.15 with ERA5):
the predictable part of flash altitude follows the environment and cloud top, while the part that matters
(unusually low flashes under tall clouds) is not predictable. Stage 2, predicted altitude and depth as inputs:
0.378 -> 0.382 (+0.004 [-0.000, +0.008]), blind storms unchanged. Not adopted.

**Prediction ranges.** For each held-out storm group, the range comes from the spread of the other groups'
out-of-fold 10-min log errors, in the same band of estimated rate, so a storm never sets its own range.

| Range | Coverage, all blocks | Coverage, active (≥ 10 LMA/min) | Median width (high / low) |
|---|---|---|---|
| 50% | 0.50 | 0.50 | ×1.5 |
| 80% | 0.79 | 0.79 | ×2.4 (≈ 0.65–1.55 × estimate) |
| 90% | 0.89 | 0.89 | ×3.7 |

The ranges are calibrated overall and widest for weak estimates (< 30 flashes / 10 min: ×5.9 for 80%). Errors
cluster by storm: per storm, the median coverage of the 80% range is 0.86, but 4 of 26 storms fall below 0.5 (the
per-storm offset). Storm totals (21 storms ≥ 5000 LMA flashes): the truth is within about 0.78–1.21 × the estimate for
76% of storms, against a nominal 80%.
Outputs: `predictions/baseline_<family>.parquet`, `predictions/baselines_<family>.json`,
`predictions/final_intervals.parquet` and `.json`.

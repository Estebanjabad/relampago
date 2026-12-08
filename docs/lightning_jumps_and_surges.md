# Lightning jumps, surges and a 10-minute nowcast from GLM — RELAMPAGO

Study notes, November–December 2026. All numbers are out-of-fold: 5-fold storm-group cross-validation
(`models/cache/outer_folds.csv`, 30 storm groups), with LMA as truth and only satellite data as input. Interactive
results: the storm viewer's **Jumps** and **Surges** tabs.

## 1. Question

The flash-rate model (6-km GLM objects, final model `abl_simple5_link6`) estimates each storm's LMA flash rate
from GLM and ABI. Can the same satellite data warn that a storm's lightning is about to increase sharply (a
"lightning jump", a known precursor of severe weather)?

Short answer:
- **Exact jumps:** no.
- **Sustained surges:** yes.
- **10-minute rate forecast:** yes, a useful one.
- **The flash-rate model's estimate does not help with the timing.**

## 2. Lightning jumps (Schultz et al. 2009) cannot be detected reliably

**Truth** (`models/jumps/truth.py`)
- LMA flashes are tracked as cells: 5-min window, 4-km link, the same causal tracker as the GLM objects.
- The 2σ rule is applied per cell: the 2-min rate is at least 10/min and its change is more than 2σ above the previous 10 min.
- This gives **566 cell jumps**.
- **277** of them are **lasting**: the rate 6–15 min later is at least 1.5× the rate before.
- A per-GLM-object variant gives 606 jumps (289 lasting).

**Detectors at about 1 false alert per active hour, ±2 min** (`models/jumps/detect.py`, `classifier.py`)

| Reference jumps | Rule on raw GLM | Rule on the model's estimate | Classifier |
|---|---|---|---|
| All 2σ cell jumps | 12% | 10% | 15% |
| Lasting cell jumps | 16% | 13% | 22% |
| Per-object jumps | 25% | 19% | 22% |
| Lasting per-object jumps | 26% | 24% | 29% |

Hardly any jumps are warned 5 or more minutes ahead: 4–9% of lasting jumps.

**Why**

1. **The truth is fragile.** The same LMA rule run on a slightly different tracking (6-km window objects) finds only
   57% of the reference jumps (66% at ±5 min). Half of the 2σ jumps are brief bursts.
2. **GLM sees too little of the surge.** At a jump GLM counts a median 8.8 flashes/min against 30 for LMA (about
   30%). In 6% of jumps GLM sees nothing at all. GLM rises 1.5× at only 34% of jumps.
3. **The flash-rate model adds level, not timing.**
   - A 2σ test is unchanged when a series is multiplied by a slowly varying factor, and that is mostly what the
     estimator does.
   - Its minute-to-minute changes are GLM's: it rises 1.5× at 34% of jumps, exactly like GLM.
   - The only other inputs are slower (ABI every 10 min, 5–10-min flash statistics) or derived from GLM.

**Storm delimitation is not the bottleneck** (`cluster_compare.py`, `radar_cells.py`, `radar_compare.py`)
- **Segmenters:** we compared single linkage, density-peak splitting with watershed, HDBSCAN, and peak tracking
  (Hungarian matching).
- **Agreement with radar cells:** RMA1, 35 dBZ above −10 °C, h-maxima watershed. Adjusted Rand index (ARI):
  - link: 0.48 (LMA) / 0.45 (GLM);
  - peaks: 0.67 / 0.65.
- **Jump detection is still low.** At most 7–9% of radar-cell jumps are caught at 1 false alert/h.
- **Flash-rate model with peak-split objects:** log error 0.376, against 0.378 for link objects
  (−0.002 [−0.014, +0.008]). The 6-km link objects stay.

**Precursors exist on average but are weak per storm**
- **Radar** (`radar_props.py`, `radar_lead.py`, `radar_composite.py`):
  - ice mass, 40-dBZ echo top and maximum reflectivity above −10 °C rise 8–16 min before lasting jumps, compared
    with controls matched on flash rate;
  - per event, "jump in the next 15 min" reaches AUC 0.68 (radar) and 0.62 (GLM).
- **1-minute GOES-16 mesoscale sectors** (`abi1min.py`, `abi_lead.py`, `abi_lead_simple.py`):
  - cloud tops cool significantly from 16–32 min before radar-cell jumps;
  - overshooting-top contrast rises from 8 min before;
  - per event, logistic AUC: GLM 0.66, ABI 0.66, GLM + ABI 0.68, GLM + radar 0.69.

## 3. Surges: the question that can be answered

**Definition** (`models/jumps/surge.py`)
- **Unit:** a 6-km GLM object at one minute.
- **Surge:** the object's mean LMA rate over the next 10 min is at least 2× its mean over the last 10 min, and at
  least 10 flashes/min.
- **Excluded:** objects younger than 10 min, and minutes around a merge.
- **Counts:** 32,745 object-minutes, 3.2% of them surge minutes, 165 surge episodes (0.8 per active hour).

**Model and fair evaluation**
- **Model:** LightGBM on 62 object features:
  - GLM rate and trend ~40%;
  - ABI cloud-top features ~16%;
  - flash size and energy ~15–20%;
  - life cycle and context ~20%.
- **Calibration:** isotonic, fitted on inner-CV predictions of the training storms.
- **Alert thresholds:** chosen on the training storms, then applied unchanged to the held-out storms.

| Forecaster | AUC | AUC, big objects¹ | Warned / wrong alerts per h | Warned / wrong alerts per h | Median lead |
|---|---|---|---|---|---|
| LightGBM, object features | 0.87 | 0.83 | 44% / 0.71 | 70% / 1.86 | 3–4 min (38–43% ≥ 5 min) |
| GLM rate trend (logistic) | 0.79 | 0.73 | 38% / 0.65 | 53% / 1.40 | 1–2 min |
| True LMA trend (reference) | 0.83 | 0.77 | 50% / 0.90 | 60% / 1.47 | ~1 min |

¹ "Big" = at least 20 GLM flashes in the 10-min window. Tiny objects are 53% of minutes and inflate AUC by about 0.04.
They don't change the alert numbers.

**What the surge results show**
- Calibrated probabilities are reliable up to about 30%. Brier skill is 0.10.
- **Definition sensitivity:** from 1.5× to 3× and from 5 to 20 flashes/min, the LightGBM AUC is 0.85–0.88, against
  0.78–0.81 for the GLM trend.
- **Surges are real storm changes, not tracking artefacts** (`surge_size.py`):
  - 96% of surges also raise the LMA rate of everything within 25 km by at least 1.5×;
  - fragment objects almost never surge.
- **Misses are borderline surges:** short (median 4 vs 9 surge-minutes) and weak (2.2× vs 2.8×). They come from the
  same environments as the warned ones.
- **What did not help:**

  | Addition | Effect |
  |---|---|
  | The flash-rate model's estimate | AUC 0.879 vs 0.877 |
  | 1-min ABI cooling per object (`abi_objects.py`) | AUC 0.883 both; warned 57% vs 60% |
  | ERA5 environment + neighbouring storms (`env_neigh.py`) | AUC +0.018 [0.009, 0.028] and AP 0.19 → 0.24, but no more surges warned at equal false alarms |

## 4. How much will it rise? (`models/jumps/surge_rise.py`)

**Model**
- LightGBM quantile regression (13 levels) of the rise factor (next 10 min ÷ last 10 min).
- The forecast distribution is recalibrated with inner-CV PIT values (Kuleshov et al. 2018).

**Results**
- **Skill:** R² 0.32 (0.33 on big objects), against 0.25 for a linear GLM trend and 0.26 for a linear true-LMA
  trend. The typical error is a factor of 1.45.
- **Honest ranges:** after calibration the 80% range contains the truth 81% of the time (73% before) and the 90%
  range 91%, consistent in every fold.
- **Cautious:**
  - a rise of 1.6× or more is forecast for only 436 of 32,745 minutes, and when it is, 53% really double;
  - forecasts of 0.8× or less (59% of minutes) are followed by doubling only 1% of the time.
- **Same skill as the threshold-specific classifiers:** on big objects the single rise model matches the dedicated
  yes/no classifiers (AUC 0.79 vs 0.80 at 1.5×, 0.83 vs 0.82 at 2×, 0.82 vs 0.83 at 3×). The share of surges warned
  agrees within the threshold-grid noise (about ±5 points).

## 5. A 10-minute nowcast (`models/jumps/nowcast.py`)

**Setup**
- **Target:** each object's mean LMA rate over the next 10 min.
- **Model:** LightGBM quantile regression with calibrated ranges.
- **Inputs:** the object features plus the flash-rate model's estimate, taken from the nested estimators
  `abl_jnest<k>`, which never saw the test storms.

| Forecaster | Typical error, all | Median abs. error, big objects | Before a fall | Before a rise (forecast ÷ actual) |
|---|---|---|---|---|
| Flash-rate estimate held constant | ×1.86 | 8.7 /min | ×3.06 | 0.47 |
| True LMA held constant (reference) | ×1.67 | 6.6 /min | ×3.06 | 0.50 |
| Estimate × rise forecast | ×1.54 | 5.9 /min | ×2.10 | 0.52 |
| **Nowcast** | **×1.47** | **5.3 /min** | **×1.86** | 0.50 |

**What the nowcast shows**
- **The gain comes mostly from decay.** Storms tracked while active usually weaken over the next 10 min:
  - holding the rate constant over-forecasts by a median 1.45×;
  - the nowcast is unbiased (1.00×).
- **Rises are not anticipated.** Every forecaster gives about half the real rate before a rise, and there the 80%
  range contains the truth only 60% of the time (82% overall). For rises, the surge probability is the warning
  to use.

## 6. Conclusions

1. **The flash-rate model and lightning-jump detection answer different questions.** A better rate estimate does not
   give better jump detection: the improvement is in the level, while the jump signal is in the timing, and GLM
   partly misses the timing during intensification.
2. **Asking about sustained surges, as probabilities, turns an unanswerable question into a useful one.** About half
   of the surges are warned at about one wrong alert per hour, typically 3–4 min ahead.
3. **The useful early signal is in the satellite object features,** not in the rate itself: flash size, cloud-top
   cooling, storm age and growth.
4. **With 30 storm groups and 165 surges, no extra data source changed the picture** (radar, 1-min ABI, ERA5), and
   neither did doubling the storms with the Houston LMA (section 7).

## 7. Houston: do storms from another LMA network help?

**Data** (`models/houston/`)
- Houston LMA flash files, June–September 2022 (NCAR/EOL dataset 619.005): 52 days with lightning.
- GOES-16 GLM and ABI from the same pipeline (`RELAMPAGO_CENTER=29.76,-95.37`).
- **Common flash rule:** at least 10 sources with χ² ≤ 1 from at least 6 stations. The Houston files contain nothing
  looser, so RELAMPAGO is recounted to match (`RELAMPAGO_LMA_MIN_POINTS=10`, `RELAMPAGO_LMA_CHI2_MAX=1`). This keeps
  about 60% of the thesis flashes.
- **GLM sees fewer of Houston's flashes:** within 100 km, LMA/GLM is 2.99 in Houston against 2.43 at RELAMPAGO.

**Flash-rate model** (`transfer.py`). Log error on active 10-min periods, 5-fold storm cross-validation:

| Training | Houston | RELAMPAGO |
|---|---|---|
| Same site | **0.328** | **0.472** |
| Both sites | 0.350 (+0.022 [+0.008, +0.037]) | 0.481 (+0.009 [−0.012, +0.034]) |
| Both sites + site input | 0.350 | 0.479 (+0.007 [−0.014, +0.030]) |
| Other site only | 0.406 | 0.549 |
| GLM × ratio, same site | 0.418 | 0.669 |

- **The model transfers:** trained on one continent, it beats the other site's own GLM × ratio baseline, and its
  overall level is unbiased.
- **Pooling doesn't help:** each site's level of LMA relative to GLM is its own, and the transfer penalty is almost
  entirely at the storm level.

**Surge, rise and nowcast models** (`surge_sites.py`). Same definitions as section 3, on the strict target:
Houston 81 surge episodes, RELAMPAGO 108.

| Target site | Training | Surge AUC | AP | Rise R² | Nowcast error |
|---|---|---|---|---|---|
| Houston | Same site | 0.832 | 0.12 | 0.250 | ×1.408 |
| Houston | Both sites | **0.876** (+0.044 [+0.029, +0.058]) | **0.19** | 0.266 | ×1.401 |
| Houston | Other site only | 0.863 | 0.15 | 0.191 | ×1.438 |
| RELAMPAGO | Same site | 0.886 | 0.14 | 0.264 | ×1.448 |
| RELAMPAGO | Both sites | 0.893 (+0.007 [−0.004, +0.020]) | 0.15 | 0.272 | ×1.439 |
| RELAMPAGO | Other site only | 0.887 | 0.16 | 0.200 | ×1.476 |

- **Surge precursors are universal.** A surge model trained only on Houston ranks RELAMPAGO's surges as well as
  RELAMPAGO's own model does (AUC 0.887 vs 0.886).
- **How much a storm rises is partly site-specific:** rise R² drops by 0.06 when transferred.
- **Pooling helps the smaller site.** Houston gains clearly: AUC +0.04, AP 0.12 → 0.19.
- **RELAMPAGO gains nothing visible.** AUC, rise and the share of surges warned change by less than their noise. The
  nowcast error improves by under 1%.

**Conclusion.** Another network's storms confirm that the satellite precursors of surges are general, not a feature of
one campaign. They don't improve the RELAMPAGO models: the limit is in what GLM and ABI can see, not in the number of
storms.

## 7b. Ceiling: what if the flash-rate history were known exactly? (`models/jumps/surge_oracle.py`)

The surge model given each object's TRUE LMA rate for each of the last 10 minutes (impossible in practice):

| | AUC | AP | Warned at <= 1 wrong alert/h | Median lead |
|---|---|---|---|---|
| Surge model (GLM + ABI) | 0.874 | 0.19 | 44% (0.71/h) | 3 min |
| + true LMA history | 0.906 | 0.27 | 58% (0.81/h) | 2 min |

A perfect flash-rate estimate would warn about 14 more surges in 100, with slightly less lead; the flash-rate model's
estimate adds nothing (its per-object error, about x1.5, is as large as the surge itself). The remaining 40% are not
predictable from the past at all: they need information about the coming updraft pulse, and radar and 1-minute ABI
gave only weak signals (sections 2-3).

## 7c. Detecting a surge as it happens (`models/jumps/surge_detect.py`)

Jumps matter because they precede severe weather, so a surge flagged a few minutes after it starts is still useful.
Same objects and 165 episodes as section 4. The rate visibly doubles (3-min mean >= 2x) a median 5 min after the label
onset; an episode is detected by an alert from 5 min before the onset to 5 min after the doubling, and any other alert
is wrong. Nested storm CV and inner-CV thresholds as in surge.py.

| Detector | AUC | Detected at ~0.5 wrong/h | at ~1 wrong/h | at ~2 wrong/h |
|---|---|---|---|---|
| GLM trend rule (logistic) | 0.754 | 35% (0.39/h) | 44% (0.62/h) | 68% (1.58/h) |
| LightGBM, GLM + ABI | 0.869 | 34% (0.36/h) | 58% (0.94/h) | 75% (1.92/h) |
| + the flash-rate model's estimate | 0.873 | 32% (0.31/h) | 56% (0.88/h) | 75% (1.95/h) |
| *True LMA history only (reference)* | 0.827 | 41% | 66% | 85% |
| *LightGBM + true LMA history (reference)* | 0.903 | 65% (0.51/h) | 77% (0.88/h) | 85% (1.98/h) |

Detections come a median 1-3 min before the rate has doubled. Allowing late detection raises the share caught at about
1 wrong alert per hour from 44% (forecast, section 4) to 58%. The flash-rate estimate still adds nothing; perfect
knowledge of the object's flash rate would add about 20 points at <= 1 wrong/h and 30 points at 0.5/h.

## 8. Reproduce

Run from the home folder with `python -P <script>`:

1. `models/jumps/surge.py`
   - Set the definition with `SURGE_RATIO` and `SURGE_MIN_RATE`.
   - Add extra feature files with `SURGE_EXTRA`, `SURGE_EXTRA_ONLY` and `SURGE_TAG`.
   - Output: `models/cache/jumps/surge/r<ratio>_m<rate>[_tag]/`.
2. `models/jumps/surge_rise.py` → `.../surge/rise/`
3. `models/jumps/nowcast.py` → `.../surge/nowcast/`
4. `models/jumps/build_surge_view.py` → `storm_viewer/site/surges.json`. The page code is in
   `storm_viewer/parts/surges.js`, copied into `storm_viewer/site/index.html`.
5. **Diagnostics:** `surge_size.py`, `abi_objects.py`, `env_neigh.py`.
6. **Houston** (`models/houston/`): `rank_days.py` → `cache_lma.py` → pipeline `download` / `build` with the Houston
   environment (see the module docstrings) → `transfer.py`, `surge_sites.py`.
7. **Jump study:** `truth.py`, `detect.py`, `classifier.py`, `build_view.py`, `cluster_compare.py`, `grid_jumps.py`,
   `radar_*.py`, `abi1min.py`, `abi_lead*.py`, `goes_meso_check.py`.

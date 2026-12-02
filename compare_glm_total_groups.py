"""Run in the existing notebook AFTER December-April grouping:

    %run -i compare_glm_total_groups.py

Requires df, FEATURES, LGB_PARAMS, purged_splits, OUTER_FOLDS, OUT_DIR.
Uses extracted features only; does not read ABI or refit the GAM.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from IPython.display import display

required = ['df', 'FEATURES', 'LGB_PARAMS', 'purged_splits', 'OUTER_FOLDS', 'OUT_DIR']
missing = [name for name in required if name not in globals()]
if missing:
    raise RuntimeError(f'Run imports, configuration, temporal grouping and model definitions first. Missing: {missing}')

# Work on a copy; the existing experiment's df and oof remain available.
groups_df = df.copy().reset_index(drop=True)
groups_df['datetime'] = pd.to_datetime(groups_df['datetime'], utc=True)
if not groups_df.datetime.is_monotonic_increasing or groups_df.datetime.duplicated().any():
    raise ValueError('df must be sorted by unique scan timestamps.')
required_columns = set(FEATURES) | {'datetime', 'cv_group', 'lma_count', 'satellite_active'}
if required_columns - set(groups_df.columns):
    raise ValueError(f'Missing columns: {sorted(required_columns-set(groups_df.columns))}')

# Equivalent to sum(n_groups_flash) ONLY if group metadata are complete.
# The cached means do not retain the number of nonmissing group measurements.
# If metadata are incomplete, treat this as an estimated group total and rebuild
# the GLM aggregation with explicit metadata-completeness checks before reporting it.
groups_df['glm_total_groups'] = groups_df['glm_mean_groups'] * groups_df['glm_count']
if not np.allclose(groups_df['glm_total_groups'], groups_df['glm_groups_x_count'], equal_nan=True):
    raise ValueError('Cached interaction differs from count * mean groups; inspect feature construction.')

# Same lag definition as the supplied notebook: previous eligible scan 12-18 min ago.
dt_minutes = groups_df.datetime.diff().dt.total_seconds() / 60.0
valid_lag = dt_minutes.between(12, 18)
groups_df['glm_total_groups_lag1'] = groups_df.glm_total_groups.shift().where(valid_lag)
groups_df['dgroups_dt'] = (
    (groups_df.glm_total_groups - groups_df.glm_total_groups.shift()) / dt_minutes
).where(valid_lag)

# 1. Current reference, with total groups already present as the interaction.
# 2. Remove only total groups to measure its incremental predictive contribution.
# 3. Replace flash count and its temporal features with group-based counterparts.
#    Keep mean groups and the remaining optical/ABI features. This tests feature
#    representation, not independent information: count is recoverable from
#    total / mean groups when both are nonzero.
baseline_features = list(FEATURES)
without_total_features = [f for f in baseline_features if f != 'glm_groups_x_count']
replacement = {
    'glm_count': 'glm_total_groups',
    'glm_count_lag1': 'glm_total_groups_lag1',
    'dglm_dt': 'dgroups_dt',
}
group_primary_features = [replacement.get(f, f) for f in without_total_features]
feature_sets = {
    'baseline_with_total_groups': baseline_features,
    'baseline_without_total_groups': without_total_features,
    'groups_primary': group_primary_features,
}
all_features = list(dict.fromkeys(f for fs in feature_sets.values() for f in fs))
groups_df[all_features] = groups_df[all_features].replace([np.inf, -np.inf], np.nan)
if (groups_df.glm_total_groups.dropna() < 0).any():
    raise ValueError('Negative group totals found.')

def group_metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {
        'MAE': mean_absolute_error(y, pred),
        'RMSE': np.sqrt(mean_squared_error(y, pred)),
        'R2': r2_score(y, pred) if len(y)>1 and np.var(y)>0 else np.nan,
        'bias_pred_minus_true': np.mean(pred-y),
    }

# Reproduce deterministic grouped/purged splits on the CURRENT filtered data.
groups_splits = list(purged_splits(groups_df, OUTER_FOLDS))
groups_oof = groups_df[['datetime','cv_group','satellite_active','glm_count','lma_count']].copy()
groups_oof['fold'] = -1
for name in feature_sets:
    groups_oof[name] = np.nan
groups_fold_rows = []
for fold, (train_idx, valid_idx) in enumerate(groups_splits, 1):
    train, valid = groups_df.iloc[train_idx], groups_df.iloc[valid_idx]
    groups_oof.loc[valid_idx, 'fold'] = fold
    for name, features in feature_sets.items():
        if train.lma_count.eq(0).all():
            pred = np.zeros(len(valid))
        else:
            fitted = lgb.LGBMRegressor(**LGB_PARAMS)
            fitted.fit(train[features], train.lma_count)  # unweighted, fixed rounds
            pred = fitted.predict(valid[features])
        groups_oof.loc[valid_idx, name] = pred
        groups_fold_rows.append({'fold':fold, 'model':name,
                                 **group_metrics(valid.lma_count, pred)})
    print(f'Completed fold {fold}/{len(groups_splits)}')
assert (groups_oof.fold > 0).all()
assert np.isfinite(groups_oof[list(feature_sets)].to_numpy()).all()

summary_rows = []
for subset, mask in {
    'all': np.ones(len(groups_df), dtype=bool),
    'satellite_active': groups_df.satellite_active.astype(str).str.lower().eq('true').to_numpy(),
    'glm_positive': groups_df.glm_count.gt(0).to_numpy(),
}.items():
    if not mask.any():
        continue
    for name in feature_sets:
        summary_rows.append({'subset':subset, 'model':name, 'n':int(mask.sum()),
                             **group_metrics(groups_df.loc[mask,'lma_count'], groups_oof.loc[mask,name])})
groups_summary = pd.DataFrame(summary_rows)
groups_fold_metrics = pd.DataFrame(groups_fold_rows)
print('\nLower MAE/RMSE and higher R2 are better. Compare models within each subset.')
display(groups_summary.round(4))
print('\nFold RMSE:')
display(groups_fold_metrics.pivot(index='fold', columns='model', values='RMSE').round(2))

groups_output = Path(OUT_DIR) / 'total_groups_experiment'
groups_output.mkdir(parents=True, exist_ok=True)
groups_summary.to_csv(groups_output/'groups_model_summary.csv', index=False)
groups_fold_metrics.to_csv(groups_output/'groups_fold_metrics.csv', index=False)
groups_oof.to_csv(groups_output/'groups_oof_predictions.csv', index=False)
(groups_output/'feature_sets.json').write_text(json.dumps(feature_sets, indent=2))
print('Saved results to', groups_output.resolve())

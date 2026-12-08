"""Ceiling test for the surge model: the TRUE LMA history of each object (last 10 minutes, per minute) as extra inputs,
impossible in practice. Writes models/cache/jumps/surge_oracle/oracle_lma_past.parquet; then run
SURGE_EXTRA=models/cache/jumps/surge_oracle/oracle_lma_past.parquet SURGE_TAG=oracle python -P models/jumps/surge.py
Result 2026-12-08 (model gbm_extra): AUC 0.874 -> 0.906, AP 0.19 -> 0.27, warned 44% -> 58% at <= 1 wrong/h
(0.71 -> 0.81 wrong/h), median lead 3 -> 2 min."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MIN = 60_000_000_000
O = pd.read_parquet(ROOT / 'models/cache/paper_link6/objects.parquet', columns=['obj', 'time_ns', 'lma'])
s = O.set_index(['obj', 'time_ns']).lma
X = pd.DataFrame({'cell': O.obj.to_numpy(), 'time_ns': O.time_ns.to_numpy()})
lag = np.stack([s.reindex(list(zip(O.obj, O.time_ns - k * MIN))).fillna(0).to_numpy() for k in range(10)], 1)
for k in range(10):
    X[f'or_lma_lag{k}'] = np.log1p(lag[:, k])
X['or_past10'] = np.log1p(lag.mean(1)); X['or_last3'] = np.log1p(lag[:, :3].mean(1))
X['or_rise'] = np.log1p(lag[:, :5].mean(1)) - np.log1p(lag[:, 5:].mean(1))
out = ROOT / 'models/cache/jumps/surge_oracle'; out.mkdir(parents=True, exist_ok=True)
X.to_parquet(out / 'oracle_lma_past.parquet'); print(X.shape)

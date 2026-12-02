"""Lead time of hits in the early-warning run (RELAMPAGO_JUMP_RUN=lead10): share of jumps warned >= 5 min ahead."""
import os, sys, json
from pathlib import Path
os.environ.update(RELAMPAGO_JUMP_LEAD='10', RELAMPAGO_JUMP_LAG='2', RELAMPAGO_JUMP_KM='20')
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import detect as D
op = pd.read_parquet(D.CACHE / 'op_alerts_lead10.parquet'); TJ = pd.read_parquet(D.CACHE / 'truth_jumps.parquet')
out = {}
for d in ('schultz2', 'sustained2'):
    T = TJ[TJ.definition == d].reset_index(drop=True)
    for det in ('glm', 'pred', 'clf'):
        A = op[(op.detector == det) & (op.definition == d)].reset_index(drop=True)
        ma, mt, dts = D.match_alerts(A, T)
        out[f'{det}_{d}'] = dict(hits=int(mt.sum()), ahead5=int((dts <= -5).sum()), ahead1_4=int(((dts < 0) & (dts > -5)).sum()),
                                 at_after=int((dts >= 0).sum()), pod_ahead5=round(float((dts <= -5).sum() / len(T)), 3))
(D.CACHE / 'lead_stats_lead10.json').write_text(json.dumps(out)); print(out)

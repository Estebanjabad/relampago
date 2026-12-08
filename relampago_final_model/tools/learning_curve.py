"""Would more storms help? The offset model (alone, ABI minutes) trained on a random share of the training storm groups
of each fold. Run: python -E -P tools/learning_curve.py  (from relampago_final_model/) -> predictions/learning_curve.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import final_model as FM  # noqa: E402
import metrics as MET  # noqa: E402

T = FM.T; has = T.abi_age_min.notna().to_numpy(); Tk = T[has].reset_index(drop=True)
full_splits = MET.logo_splits


def subsampled(frac, rep):
    def splits(Tm):
        cg = Tm.cv_group.to_numpy()
        for g, tr, va in full_splits(Tm):
            others = np.unique(cg[tr]); rng = np.random.default_rng([rep, int(frac * 100), len(va)])
            keep = rng.choice(others, max(2, round(frac * len(others))), replace=False)
            yield g, tr[np.isin(cg[tr], keep)], va
    return splits


res = {}
for frac in (0.25, 0.5, 0.75):
    for rep in range(3):
        MET.logo_splits = subsampled(frac, rep)
        p = FM.run(has, FM.F_ABI, FM.BG_FEATURES, True)
        r = MET.evaluate(Tk, p[has], f'{frac}-{rep}')
        res.setdefault(str(frac), []).append(round(float(r['logRMSE_10min_active']), 4))
        print(frac, rep, res[str(frac)][-1], flush=True)
MET.logo_splits = full_splits
res['1.0'] = [0.3787]
(HERE / 'predictions' / 'learning_curve.json').write_text(json.dumps(res, indent=1))
print({k: round(float(np.mean(v)), 4) for k, v in res.items()})

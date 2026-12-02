"""Add whole UTC days that are missing from df_lma_definitive / df_glm_definitive to data_clean/.

LMA from the GHRC level-2 archives in ~/lma_l2 (models/lma_from_l2.py, verified on 2019-03-03),
GLM from the official L2 files in glm_l2/hours (models/glm_from_l2.py, verified on 2018-12-14 and 2019-02-10).
The outage rules of RELAMPAGO_data_cleaning.ipynb (cell 7) are applied to the added days.
Re-running is safe: rows of the given days are replaced, never duplicated. The originals are kept once in
data_clean/before_added_days/.

python -P models/add_days.py 20190211 20190304
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'models'))
import glm_from_l2 as G  # noqa: E402
import lma_from_l2 as L  # noqa: E402

CLEAN = ROOT / 'data_clean'
BACKUP = CLEAN / 'before_added_days'
FILES = ['glm_clean.parquet', 'lma_clean.parquet', 'lma_unreliable_periods.csv', 'cleaning_report.json']


def outage_rows(lma, glm, day0, day1):
    """RELAMPAGO_data_cleaning.ipynb cell 7, restricted to [day0, day1)."""
    g100 = glm.loc[glm.distance_km <= 100, 'time']
    lt = lma.time.astype('int64').to_numpy(); gt = np.sort(g100.astype('int64').to_numpy())
    rows = []
    for i in np.flatnonzero(np.diff(lt) > 10 * 60e9):
        a, b = lt[i], lt[i + 1]
        ng = np.searchsorted(gt, b) - np.searchsorted(gt, a)
        if ng >= 30:
            rows.append(('unreliable', pd.Timestamp(a, tz='UTC'), pd.Timestamp(b, tz='UTC'), int(ng), 0, 'LMA silent > 10 min while GLM active'))
    bins = pd.DataFrame({'lma': lma.groupby(lma.time.dt.floor('10min')).size(),
                         'glm': g100.groupby(g100.dt.floor('10min')).size()}).fillna(0)
    sus = bins[(bins.glm >= 30) & (bins.lma / bins.glm < 0.3)]
    for t, r in sus.iterrows():
        rows.append(('suspect', t, t + pd.Timedelta(minutes=10), int(r.glm), int(r.lma), 'LMA/GLM < 0.3 in a 10-min bin with GLM >= 30'))
    bad = pd.DataFrame(rows, columns=['status', 'start', 'end', 'glm_flashes', 'lma_flashes', 'reason'])
    return bad[(bad.end > day0) & (bad.start < day1)]


def main(days):
    BACKUP.mkdir(exist_ok=True)
    for f in FILES:
        if not (BACKUP / f).exists():
            shutil.copy2(CLEAN / f, BACKUP / f)
    lma = pd.read_parquet(CLEAN / 'lma_clean.parquet'); glm = pd.read_parquet(CLEAN / 'glm_clean.parquet')
    per = pd.read_csv(CLEAN / 'lma_unreliable_periods.csv')
    report = json.loads((CLEAN / 'cleaning_report.json').read_text())
    glm_radius = pd.read_parquet(BACKUP / 'glm_clean.parquet', columns=['distance_km']).distance_km.max()
    added = report.get('added_days', {})
    for day in days:
        d0 = pd.Timestamp(f'{day[:4]}-{day[4:6]}-{day[6:]}', tz='UTC'); d1 = d0 + pd.Timedelta(days=1)
        new_l = L.day_rows(day)[lma.columns]
        new_g = G.day_rows(d0.tz_localize(None), max_km=glm_radius)[glm.columns]
        n_l_old = int(((lma.time >= d0) & (lma.time < d1)).sum()); n_g_old = int(((glm.time >= d0) & (glm.time < d1)).sum())
        lma = pd.concat([lma[(lma.time < d0) | (lma.time >= d1)], new_l], ignore_index=True)
        glm = pd.concat([glm[(glm.time < d0) | (glm.time >= d1)], new_g], ignore_index=True)
        st = pd.to_datetime(per.start, utc=True, format='ISO8601')
        per = per[~((st >= d0) & (st < d1))]
        bad = outage_rows(lma.sort_values('time'), glm, d0, d1)
        per = pd.concat([per, bad.assign(start=bad.start.astype(str), end=bad.end.astype(str))], ignore_index=True)
        added[day] = {'lma_rows': len(new_l), 'glm_rows': len(new_g), 'replaced_lma_rows': n_l_old, 'replaced_glm_rows': n_g_old,
                      'unreliable_periods': int((bad.status == 'unreliable').sum()), 'suspect_periods': int((bad.status == 'suspect').sum()),
                      'source': 'GHRC relampagolma v1 level-2 + GOES-16 GLM L2 LCFA (models/add_days.py)'}
        print(day, added[day])
        if len(bad):
            print(bad.to_string(index=False))
    lma = lma.sort_values('time').reset_index(drop=True); glm = glm.sort_values('time').reset_index(drop=True)
    per = per.assign(_s=pd.to_datetime(per.start, utc=True, format='ISO8601')).sort_values('_s').drop(columns='_s')
    lma.to_parquet(CLEAN / 'lma_clean.parquet', index=False); glm.to_parquet(CLEAN / 'glm_clean.parquet', index=False)
    per.to_csv(CLEAN / 'lma_unreliable_periods.csv', index=False)
    report['added_days'] = added
    (CLEAN / 'cleaning_report.json').write_text(json.dumps(report, indent=1))
    print(f'data_clean updated: LMA {len(lma)} rows, GLM {len(glm)} rows, periods {len(per)}')


if __name__ == '__main__':
    main(sys.argv[1:])

"""Storm-event viewer: register model iterations and build the web page data.

Register an iteration (per-minute LMA predictions aligned to minute timestamps):
    import storm_viewer as SV
    SV.register_iteration('objects_avg', 'Storm objects, average', 'what changed ...', times, pred)

Rebuild the page data (writes storm_viewer/site/data.json; the page is site/index.html):
    python storm_viewer/storm_viewer.py

Each iteration is stored as iterations/<id>.parquet (time, pred) + iterations/<id>.json (name, description,
created, metrics). The page lists them in creation order; the newest is shown by default.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import relampago_lib as R  # noqa: E402

ITER = HERE / 'iterations'
SITE = HERE / 'site'
MIN_EVENT_LMA = 100          # events with fewer LMA flashes are left out of the page
DROPOUTS = HERE.parent / 'data_clean' / 'lma_unreliable_periods_dropouts.csv'


def dropout_mask(times):
    """True for minutes inside an LMA station-dropout period (models/lma_dropouts.py)."""
    t = pd.DatetimeIndex(times); keep = np.zeros(len(t), bool)
    d = pd.read_csv(DROPOUTS, parse_dates=['start', 'end'])
    d = d[(d.status == 'unreliable') & d.reason.str.startswith('LMA station dropout')]
    for _, p in d.iterrows():
        keep |= (t < p.end) & (t + pd.Timedelta(minutes=1) > p.start)
    return keep


def rescore_all(table):
    """Re-score every iteration on `table` (minutes with ABI and without LMA dropouts); the previous scores are kept
    once as metrics_with_dropouts."""
    T = table.set_index('time')
    for f in ITER.glob('*.json'):
        meta = json.loads(f.read_text())
        d = pd.read_parquet(ITER / f"{meta['id']}.parquet")
        d = d[d.time.isin(T.index) & np.isfinite(d.pred)]
        sub = T.loc[d.time].reset_index(); keep = sub.abi_age_min.notna().to_numpy()
        m = R.evaluate(sub[keep].reset_index(drop=True), d.pred.to_numpy()[keep], meta['name'])
        meta.setdefault('metrics_with_dropouts', meta.get('metrics', {}))
        meta['metrics'] = {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                           for k, v in m.items() if k != 'model'}
        f.write_text(json.dumps(meta, indent=2))


def register_iteration(it_id, name, description, times, pred, table=None):
    """Save one iteration. times: per-minute UTC timestamps; pred: LMA flashes per minute."""
    ITER.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame({'time': pd.DatetimeIndex(times), 'pred': np.asarray(pred, float)})
    d.to_parquet(ITER / f'{it_id}.parquet', index=False)
    metrics = {}
    if table is not None:
        # scored on minutes with an ABI scan only, so every iteration is compared on the same minutes
        sub = table.set_index('time').loc[d.time].reset_index()
        keep = sub.abi_age_min.notna().to_numpy()
        sub = sub[keep].reset_index(drop=True)
        m = R.evaluate(sub, d.pred.to_numpy()[keep], name)
        metrics = {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                   for k, v in m.items() if k != 'model'}
    meta = {'id': it_id, 'name': name, 'description': description,
            'created': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'metrics': metrics}
    old = ITER / f'{it_id}.json'
    if old.exists():                       # keep the original creation time when re-registering
        meta['created'] = json.loads(old.read_text()).get('created', meta['created'])
    (ITER / f'{it_id}.json').write_text(json.dumps(meta, indent=2))
    return meta


def build(table=None):
    T = R.build_minute_table() if table is None else table
    t_ns = T.time.astype('int64').to_numpy()
    drop = dropout_mask(T.time)
    metas = sorted((json.loads(p.read_text()) for p in ITER.glob('*.json')), key=lambda m: m['created'])
    preds = {}
    for m in metas:
        d = pd.read_parquet(ITER / f"{m['id']}.parquet")
        s = pd.Series(d.pred.to_numpy(), index=d.time.astype('int64').to_numpy())
        preds[m['id']] = s.reindex(t_ns).to_numpy()          # NaN where the iteration has no prediction
    events = []
    ev = T.dropna(subset=['event_id'])
    for eid, part in ev.groupby('event_id'):
        if part.lma.sum() < MIN_EVENT_LMA:
            continue
        idx = part.index.to_numpy()
        t0 = part.time.iloc[0]
        off = ((t_ns[idx] - t_ns[idx[0]]) // 60_000_000_000).astype(int)
        e = {'id': int(eid), 't0': t0.isoformat(), 'group': part.cv_group.iloc[0],
             'm': off.tolist(), 'lma': part.lma.astype(int).tolist(), 'glm': part.glm.astype(int).tolist(),
             'abi': part.abi_age_min.notna().astype(int).tolist(), 'pred': {}}
        if drop[idx].any():
            e['drop'] = drop[idx].astype(int).tolist()
        for k, p in preds.items():
            v = p[idx]
            e['pred'][k] = [None if not np.isfinite(x) else round(float(x), 2) for x in v]
        events.append(e)
    out = {'built': datetime.now(timezone.utc).isoformat(timespec='seconds'),
           'iterations': metas, 'events': events,
           'notes': 'LMA = LMA flashes within 100 km of the LMA centre. GLM = raw GLM flashes in the same circle. '
                    'Model lines are leave-one-storm-group-out predictions (each storm predicted by a model that '
                    'never saw it). From iteration 14 on, the data include 5 UTC days missing from the original files (2018-12-30, '
                    '2019-01-03, 2019-02-11, 2019-03-04, 2019-04-01); older iterations show no line there. Grey '
                    'bands mark minutes with no ABI scan in the last 20 min: GOES-16 sent no ABI data then (e.g. '
                    '2019-04-15 12:20-15:20 UTC). Iterations 1F-3F have no value there; 4F falls back to a GLM-only '
                    'storm-object model. Amber bands mark LMA station dropouts (models/lma_dropouts.py: the share of '
                    'sources heard by >= 7 stations collapses while the remaining stations hear more): the LMA truth '
                    'undercounts there. Since 2026-11-24 these minutes are left out of training and of every score in the '
                    'table (all iterations re-scored; older scores are kept in the iteration files). Gridded baselines predict 15-min window totals, shown per minute. Table scores '
                    'use all minutes with ABI and no LMA dropout, so every iteration is compared on the same minutes. Older versions '
                    'built on the incomplete ABI file are archived in storm_viewer/iterations_archive_old_abi/.'}
    SITE.mkdir(parents=True, exist_ok=True)
    def clean(x):                          # NaN/inf are not valid JSON: write them as null
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return None if isinstance(x, float) and not np.isfinite(x) else x
    for m in out['iterations']:
        for k in ('metrics', 'metrics_with_dropouts'):
            if k in m:
                m[k] = clean(m[k])
    (SITE / 'data.json').write_text(json.dumps(out, separators=(',', ':'), allow_nan=False))
    print(f"{len(events)} events, {len(metas)} iterations -> {SITE / 'data.json'} "
          f"({(SITE / 'data.json').stat().st_size / 1e6:.2f} MB)")
    return out


if __name__ == '__main__':
    build()

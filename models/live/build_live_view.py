"""Live surge page data (live.json) from a live run or a replay of live_surge.py.

Per storm object and minute: position, GLM flashes in the last 10 min, surge probability, alerts; the GLM flashes of
the run (for the map) and the regional GLM rate. For a replay of a storm with LMA (--tables), also what happened:
the object's LMA rate and the minutes followed by a surge (batch objects matched on minute and centroid).
build() is also called by the runner every minute when it publishes to Cloudflare (live_surge.py --publish).
Run: python -E -P models/live/build_live_view.py [--out ~/live_out] [--work ~/live_work] [--tables DIR] [--label TEXT]
     [--dest storm_viewer/site/live.json]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MIN = 60_000_000_000


def build(L, t_start=None, t_end=None, tables=None, label=None, hours=8, running=False, flashes=None):
    """L: scored object-minutes (runner rows; may be None or empty). t_start/t_end: first/last minute (ns) of the run
    shown (default: from L). flashes: cleaned GLM flashes (the runner's, to avoid reading them again); otherwise
    glm.clean_flashes, which needs live_surge.setup(work) to have pointed the pipeline at the run's raw folders."""
    import numpy as np
    import pandas as pd
    from relampago import config as C, glm as G

    have = L is not None and len(L) > 0
    t1 = int(t_end) if t_end is not None else int(L.time_ns.max())
    t0 = int(t_start) if t_start is not None else int(L.time_ns.min())
    t0 = max(t0, t1 - int(hours * 60) * MIN)
    n = (t1 - t0) // MIN + 1
    objs, truth = [], None
    if have:
        L = L[(L.time_ns >= t0) & (L.time_ns <= t1)].sort_values(['time_ns', 'obj']).reset_index(drop=True)
        L['i'] = ((L.time_ns - t0) // MIN).astype(int)
        if tables:
            sys.path.insert(0, str(ROOT / 'models' / 'houston'))
            import surge_sites as SS
            O = pd.read_parquet(Path(tables).expanduser() / 'objects.parquet', columns=['obj', 'time_ns', 'cx', 'cy', 'lma'])
            O = O[(O.time_ns >= t0 - 30 * MIN) & (O.time_ns <= t1 + 30 * MIN)].sort_values(['obj', 'time_ns']).reset_index(drop=True)
            O['past'] = SS.wsum(O, 'lma', -9, 0) / 10; O['fut'] = SS.wsum(O, 'lma', 1, 10) / 10
            O['y'] = (O.fut >= SS.RATIO * O.past) & (O.fut >= SS.MIN_RATE)
            for D in (L, O):
                D['kx'] = D.cx.round(3); D['ky'] = D.cy.round(3)
            L = L.merge(O[['time_ns', 'kx', 'ky', 'lma', 'y']], on=['time_ns', 'kx', 'ky'], how='left')
            truth = float(L.lma.notna().mean())
        r1 = lambda v: [None if not np.isfinite(x) else round(float(x), 1) for x in v]
        for o, g in L.groupby('obj', sort=False):
            d = dict(id=int(o), t=g.i.tolist(), x=r1(g.cx), y=r1(g.cy), g=g.glm_10m.astype(int).tolist(),
                     p=[None if not np.isfinite(v) else round(float(v), 3) for v in g.p],
                     a=g.i[g.alert.astype(bool)].tolist(), m=g.i[g.recent_merge.astype(bool)].tolist())
            if truth is not None:
                d['l'] = [None if not np.isfinite(v) else int(v) for v in g.lma]
                d['s'] = g.i[g.y.fillna(False).astype(bool) & g.p.notna()].tolist()      # surges the model scores
            objs.append(d)

    fl = flashes
    if fl is None:
        try:
            fl = G.clean_flashes(None)
        except ValueError:                               # no GLM flash near the network in the kept hours
            fl = None
    flashes, rate = [], [0] * n
    if fl is not None and len(fl):
        tt = fl.time.astype('int64').to_numpy()
        fl = fl[(tt >= t0 - 10 * MIN) & (tt < t1 + MIN)]
        x, y = C.xy_km(fl.flash_lat.to_numpy(), fl.flash_lon.to_numpy())
        near = np.hypot(x, y) <= 160
        fi = ((fl.time.astype('int64').to_numpy() - t0) // MIN).astype(int)
        flashes = np.c_[fi[near], np.round(x[near], 1), np.round(y[near], 1)].tolist()
        rate = np.bincount(fi[(fi >= 0) & (np.hypot(x, y) <= 100)], minlength=n)[:n].tolist()

    summ = json.loads((HERE / 'train_summary.json').read_text())
    return dict(label=label or ('Live run' if truth is None else 'Replay'), replay=truth is not None,
                running=bool(running), t0=pd.Timestamp(t0, tz='UTC').isoformat(), n=int(n),
                built=pd.Timestamp.now(tz='UTC').isoformat(timespec='seconds'), thr=float(summ['alert']['threshold']),
                train=dict(warned=summ['alert']['surges_warned'], wrong_h=summ['alert']['wrong_per_active_hour'],
                           auc=summ['cv']['auc'], episodes=summ['episodes']),
                center=[C.CENTER_LAT, C.CENTER_LON], rate=rate, objects=objs, flashes=flashes,
                truth_matched=truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='~/live_out'); ap.add_argument('--work', default='~/live_work')
    ap.add_argument('--tables', default=None, help='batch tables with LMA (replays only): show what happened')
    ap.add_argument('--label', default=None); ap.add_argument('--dest', default=str(ROOT / 'storm_viewer' / 'site' / 'live.json'))
    ap.add_argument('--hours', type=float, default=8, help='keep only the last this many hours of the run')
    a = ap.parse_args()
    out, work = Path(a.out).expanduser(), Path(a.work).expanduser()
    sys.path.insert(0, str(HERE))
    import os
    import live_surge
    live_surge.setup(work)
    import pandas as pd
    L = pd.read_parquet(out / 'minutes.parquet')
    running = False
    pidf = out / 'live.pid'
    if pidf.exists():
        try:
            os.kill(int(pidf.read_text().strip()), 0); running = True
        except (OSError, ValueError):
            pass
    doc = build(L, tables=a.tables, label=a.label, hours=a.hours, running=running)
    Path(a.dest).write_text(json.dumps(doc, separators=(',', ':')))
    print(f'{a.dest}: {doc["n"]} minutes from {doc["t0"][:16]} UTC, {len(doc["objects"])} objects, '
          f'{sum(len(o["a"]) for o in doc["objects"])} alerts, {len(doc["flashes"])} GLM flashes'
          + ('' if doc['truth_matched'] is None else f', LMA matched for {doc["truth_matched"]:.0%} of object-minutes')
          + f', {Path(a.dest).stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()

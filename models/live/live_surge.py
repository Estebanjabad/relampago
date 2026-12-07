"""Live lightning-surge warnings for storms near the Córdoba LMA, from GOES GLM + ABI as the files arrive.

Every minute, for every 6-km GLM storm object: the probability that its LMA flash rate doubles (>= 2x and >= 10
flashes/min) over the next 10 min (models/live/surge_model.joblib, from train_surge.py), and an alert when it crosses the
alert threshold (upward crossing, 10-min cooldown per object; tuned to ~1 wrong alert per active hour).

How: incoming GLM files and ABI scans are written in the pipeline's own raw formats (hour parquet files of flashes /
groups / events, one .npz per ABI scan) under --work, and the pipeline's functions (relampago_final_model/relampago:
glm.clean_flashes, tables.build_objects / object_history / l2_features / abi_footprint / abi_regional) are run on a
rolling window that starts at the last minute with no GLM flash within the object radius in its 10-min window (the
tracker keeps nothing across such a minute, so the window reproduces the batch tables). Surge inputs as in training
(models/houston/surge_sites.object_feats).

Sources
  aws      NOAA's public GOES archive on AWS (GLM-L2-LCFA every 20 s; ABI full disk every 10 min), polled every 20 s
  archive  replay of already-downloaded pipeline raw files (--raw-glm, --raw-abi) on a simulated clock, for testing:
           --abi-timing batch  a scan is usable from its mid-scan time (as the batch tables; for the equivalence check)
           --abi-timing live   a scan is usable --abi-latency s after its start (as on AWS: ~600 s)
Outputs (--out): latest.json (objects of the last minute), minutes.parquet (every scored object-minute), log lines.

Run live:   python -E -P models/live/live_surge.py aws --work ~/live_work --out ~/live_out
Replay:     python -E -P models/live/live_surge.py archive --start 2019-01-25T18:00 --end 2019-01-26T00:00 \\
                --raw-glm ~/glm_l2/hours --raw-abi ~/relampago_p10_work/raw/abi --abi-timing batch --work ... --out ...
"""
import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIN = 60_000_000_000


def setup(work):
    """Point the pipeline at the live raw folders (before relampago is imported)."""
    work = Path(work).expanduser(); (work / 'raw' / 'glm').mkdir(parents=True, exist_ok=True); (work / 'raw' / 'abi').mkdir(parents=True, exist_ok=True)
    os.environ['RELAMPAGO_WORK'] = str(work)
    os.environ['RELAMPAGO_RAW_GLM'] = str(work / 'raw' / 'glm'); os.environ['RELAMPAGO_RAW_ABI'] = str(work / 'raw' / 'abi')
    sys.path.insert(0, str(ROOT / 'relampago_final_model')); sys.path.insert(0, str(ROOT / 'models' / 'houston'))


# ------------------------------------------------------------------------------------------------ raw store
class Store:
    """GLM file results -> RAW_GLM/<YYYYMMDDHH>_{flashes,groups,events,files}.parquet (partial hours rewritten)."""
    def __init__(self, C, pd):
        self.C, self.pd, self.h, self.dirty = C, pd, {}, set()

    def add(self, info, fl, gr, ev):
        tag = self.pd.Timestamp(info['file_start']).tz_convert('UTC').strftime('%Y%m%d%H')
        d = self.h.setdefault(tag, {'files': [], 'flashes': [], 'groups': [], 'events': [], 'keys': set()})
        if info['key'] in d['keys']:
            return
        d['keys'].add(info['key']); d['files'].append(info)
        if fl is not None and len(fl):
            d['flashes'].append(fl); d['groups'].append(gr); d['events'].append(ev)
        self.dirty.add(tag)

    def flush(self):
        pd, R = self.pd, self.C.RAW_GLM
        for tag in sorted(self.dirty):
            d = self.h[tag]
            order = lambda frames: sorted(frames, key=lambda f: f.file_start.iloc[0])
            for name in ('flashes', 'groups', 'events'):
                fr = order(d[name])
                t = pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()
                t.to_parquet(R / f'.{tag}_{name}.tmp', index=False); os.replace(R / f'.{tag}_{name}.tmp', R / f'{tag}_{name}.parquet')
            pd.DataFrame(sorted(d['files'], key=lambda i: str(i['file_start']))).to_parquet(R / f'.{tag}_files.tmp', index=False)
            os.replace(R / f'.{tag}_files.tmp', R / f'{tag}_files.parquet')
        self.dirty = set()

    def prune(self, keep_from):
        for p in self.C.RAW_ABI.glob('*.npz'):                  # ABI scans: the last 2 h are enough (20-min max age)
            st = self.pd.to_datetime(p.name[:13], format='%Y%j%H%M%S', utc=True, errors='coerce')
            if st is not self.pd.NaT and st < keep_from + self.pd.Timedelta(hours=24):
                p.unlink(missing_ok=True)
        cut = keep_from.floor('h')
        for tag in list(self.h):
            if self.pd.to_datetime(tag, format='%Y%m%d%H', utc=True) < cut:
                for name in ('flashes', 'groups', 'events', 'files'):
                    (self.C.RAW_GLM / f'{tag}_{name}.parquet').unlink(missing_ok=True)
                del self.h[tag]


# ------------------------------------------------------------------------------------------------ sources
class ArchiveSource:
    """Replays pipeline raw files: a GLM file is available 30 s after its start (20-s file + ~10 s delivery)."""
    def __init__(self, C, pd, np, raw_glm, raw_abi, t0, t1, abi_timing, abi_latency):
        self.C, self.pd = C, pd
        files, self.glm = [], []
        for h in pd.date_range(t0.floor('h'), t1.floor('h'), freq='h'):
            tag = f'{h:%Y%m%d%H}'
            p = Path(raw_glm) / f'{tag}_files.parquet'
            if not p.exists():
                continue
            F = pd.read_parquet(p); fl = pd.read_parquet(Path(raw_glm) / f'{tag}_flashes.parquet')
            gr = pd.read_parquet(Path(raw_glm) / f'{tag}_groups.parquet'); ev = pd.read_parquet(Path(raw_glm) / f'{tag}_events.parquet')
            by = {k: v for k, v in fl.groupby('file_start')} if len(fl) else {}
            byg = {k: v for k, v in gr.groupby('file_start')} if len(gr) else {}
            bye = {k: v for k, v in ev.groupby('file_start')} if len(ev) else {}
            for info in F.to_dict('records'):
                fs = info.get('file_start')
                if fs is None or pd.isna(fs):
                    continue
                self.glm.append((pd.Timestamp(fs).tz_convert('UTC') + pd.Timedelta(seconds=30), info,
                                 by.get(fs), byg.get(fs), bye.get(fs)))
        self.glm.sort(key=lambda r: r[0]); self.gi = 0
        self.abi = []
        for p in sorted(Path(raw_abi).glob('*.npz')):
            st = pd.to_datetime(p.stem[:13], format='%Y%j%H%M%S', utc=True)
            if not (t0 - pd.Timedelta(hours=1) <= st <= t1):
                continue
            avail = (pd.Timestamp(int(np.load(p)['time_ns']), tz='UTC') if abi_timing == 'batch'
                     else st + pd.Timedelta(seconds=abi_latency))
            self.abi.append((avail, p))
        self.abi.sort(); self.ai = 0

    def poll(self, now, store):
        n = 0
        while self.gi < len(self.glm) and self.glm[self.gi][0] <= now:
            _, info, fl, gr, ev = self.glm[self.gi]; store.add(info, fl, gr, ev); self.gi += 1; n += 1
        while self.ai < len(self.abi) and self.abi[self.ai][0] <= now:
            p = self.abi[self.ai][1]; shutil.copy(p, self.C.RAW_ABI / p.name); self.ai += 1
        return n


class AWSSource:
    """Polls NOAA's GOES archive: new GLM files (processed as the pipeline does) and complete ABI full-disk scans."""
    def __init__(self, C, pd, G, A, workers=6):
        import concurrent.futures as cf
        self.C, self.pd, self.G, self.A = C, pd, G, A
        self.seen, self.scans_done, self.pool = set(), set(), cf.ThreadPoolExecutor(workers)
        self.abi_pool, self.abi_busy = cf.ThreadPoolExecutor(1), None

    def poll(self, now, store):
        pd, G = self.pd, self.G
        keys = []
        for h in (now.floor('h') - pd.Timedelta(hours=1), now.floor('h')):
            try:
                keys += G.list_keys(f'GLM-L2-LCFA/{h:%Y}/{h:%j}/{h:%H}/', self.C.aws(h))
            except Exception as e:
                print(f'  GLM listing failed: {e!r}'[:200], flush=True)
        new = [k for k in keys if k not in self.seen]

        def one(k):
            try:
                return G._process_file(k, self.C.aws(now))
            except Exception as e:
                return {'key': k, 'status': f'error: {e}'[:300]}, None, None, None
        n = 0
        for k, (info, fl, gr, ev) in zip(new, self.pool.map(one, new)):
            self.seen.add(k)
            if 'file_start' in info:
                store.add(info, fl, gr, ev); n += 1
        if self.abi_busy is None or self.abi_busy.done():         # one ABI scan at a time, in the background
            todo = []
            for h in (now.floor('h') - pd.Timedelta(hours=1), now.floor('h')):
                try:
                    for s, v in self.A._hour_scans(h).items():
                        recent = pd.to_datetime(s[:13], format='%Y%j%H%M%S', utc=True) >= now - pd.Timedelta(minutes=40)
                        if recent and 'C13' in v and all(b in v for b in self.C.ABI_EXTRA) and s not in self.scans_done:
                            todo.append({'start': s, **v})
                except Exception as e:
                    print(f'  ABI listing failed: {e!r}'[:200], flush=True)
            if todo:
                row = sorted(todo, key=lambda r: r['start'])[-1]      # the newest complete scan
                self.scans_done.add(row['start'])
                self.abi_busy = self.abi_pool.submit(self.A.process_scan, row)
        return n


# ------------------------------------------------------------------------------------------------ engine
class Engine:
    def __init__(self, model_path, out):
        import joblib
        import numpy as np
        import pandas as pd
        from relampago import abi as A, config as C, glm as G, tables as TB
        import surge_sites as SS
        self.np, self.pd, self.A, self.C, self.G, self.TB, self.SS = np, pd, A, C, G, TB, SS
        self.M = joblib.load(model_path)
        self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True)
        self.rows, self.state = [], {}            # state: obj -> (last scored minute, was above threshold, last alert)
        self.store = Store(C, pd)

    def quiet(self, f, *a, **k):
        with contextlib.redirect_stdout(io.StringIO()):
            return f(*a, **k)

    def window_start(self, glm, m):
        """first minute after the last minute <= m whose 10-min GLM window (object radius) was empty"""
        np, pd = self.np, self.pd
        g = glm[glm.distance_km <= self.C.GLM_OBJECT_RADIUS_KM].time.astype('int64').to_numpy()
        lo = (g.min() // MIN) * MIN if len(g) else m.value
        mins = np.arange(lo, m.value + MIN, MIN)
        end = mins + MIN
        n = np.searchsorted(g, end) - np.searchsorted(g, end - self.C.WINDOW_MIN * MIN)
        empty = np.flatnonzero(n == 0)
        if len(empty) and empty[-1] == len(mins) - 1:
            return None                                          # no object at this minute
        start = mins[empty[-1] + 1] if len(empty) else mins[0]
        return pd.Timestamp(start, tz='UTC')

    def step(self, m):
        """score minute m (its data up to m + 1 min must be in). Returns the minute's object table."""
        np, pd, C, G, TB, SS = self.np, self.pd, self.C, self.G, self.TB, self.SS
        t_0 = time.time()
        self.store.flush()
        if not G.downloaded_hours():
            return None
        try:
            glm = self.quiet(G.clean_flashes, None)
        except ValueError:                                       # no GLM flash near the network in the kept hours
            self.write(m, None, 0, time.time() - t_0); return None
        glm = glm[glm.time < m + pd.Timedelta(minutes=1)].reset_index(drop=True)     # nothing after the minute
        self.flashes = glm                                       # for the live page (Publisher)
        start = self.window_start(glm, m) if len(glm) else None
        if start is None:
            self.write(m, None, 0, time.time() - t_0); return None
        minutes = pd.date_range(start, m, freq='1min')
        glm_o, _, O, Mb = self.quiet(TB.build_objects, minutes, glm, None)
        T = pd.DataFrame({'time': minutes, 'cv_group': 'live', 'abi_age_min': np.nan})
        O = TB.object_history(O, T)
        O = SS.object_feats(O.sort_values(['obj', 'time_ns']).reset_index(drop=True))
        mn = m.value
        recent_merge = SS.wsum(O.assign(mf=O.merged.astype(float)), 'mf', -9, 0) > 0
        O['recent_merge'] = recent_merge
        L = O[O.time_ns == mn].reset_index(drop=True)
        # a flash is reported in the 20-s file where it ends, so the minute's flashes can sit in the next hour's first file
        hours = set(pd.date_range((m - pd.Timedelta(minutes=12)).floor('h'), (m + pd.Timedelta(minutes=1)).floor('h'), freq='h'))
        hours &= G.downloaded_hours()
        F = self.quiet(TB.l2_features, glm_o, Mb[Mb.time_ns == mn], hours)
        L = L.merge(F, on=['time_ns', 'obj'], how='left')
        for c in ['glm_1m', 'glm_2m', 'glm_10m', 'glm_10m_all', 'glm_10m_lag10', 'glm_10m_lag20', 'peak_1m_sofar',
                  'glm_total_sofar', 'fed_max_5m', 'fed_pix_5m', 'fed_pix3_5m', 'fed_max_2m', 'minfa_5m', 'p10fa_5m', 'minfa_2m',
                  'events_pf_5m', 'pix_pf_5m', 'toe_pf_5m']:
            L['log_' + c] = np.log1p(L[c])
        L['log_energy_pf'] = np.log(L.energy_pf)
        abi_ok = any(p for p in C.RAW_ABI.glob('*.npz') if not p.name.endswith('.partial.npz'))
        if abi_ok:
            c13, ex = self.A.load_caches()
            L = L.join(TB.abi_footprint(L, ex))
            R = TB.abi_regional(pd.DataFrame({'time': [m]}), ex)
            for c in TB.REGX:
                L[c] = R[c].iloc[0]
            pos = np.searchsorted(ex['times'], mn + MIN, side='right') - 1
            age = (mn + MIN - ex['times'][pos]) / MIN if pos >= 0 else np.nan
        else:
            for c in TB.FPX + TB.REGX:
                L[c] = np.nan
            age = np.nan
        L['scored'] = (L.age >= 9) & (L.glm_10m >= 3) & ~L.recent_merge
        X = L[self.M['feats']]
        L['p_raw'] = self.M['clf'].predict_proba(X)[:, 1] if len(L) else []
        L['p'] = self.M['calib'].predict(L.p_raw) if len(L) else []
        L.loc[~L.scored, 'p'] = np.nan
        L['alert'] = False
        for i, r in L.iterrows():                               # upward crossing, 10-min cooldown per object
            last, above, last_alert = self.state.get(int(r.obj), (None, False, None))
            on = bool(r.scored and r.p >= self.M['thr'])
            prev_on = above and last == mn - MIN
            if on and not prev_on and (last_alert is None or mn - last_alert >= 10 * MIN):
                L.at[i, 'alert'] = True; last_alert = mn
            if r.scored:
                self.state[int(r.obj)] = (mn, on, last_alert)
        L['abi_age_min'] = age; L['window_start'] = start
        self.write(m, L, len(minutes), time.time() - t_0)
        return L

    def write(self, m, L, nwin, secs):
        np, pd, C = self.np, self.pd, self.C
        kd = C.KM_PER_DEG
        objs = []
        if L is not None:
            for r in L.itertuples():
                lat = C.CENTER_LAT + r.cy / kd; lon = C.CENTER_LON + r.cx / (kd * np.cos(np.radians(C.CENTER_LAT)))
                objs.append(dict(id=int(r.obj), lat=round(float(lat), 3), lon=round(float(lon), 3), glm_10m=int(r.glm_10m),
                                 age=int(r.age), p=None if not np.isfinite(r.p) else round(float(r.p), 3), alert=bool(r.alert),
                                 merge=bool(r.recent_merge)))
            keep = ['obj', 'time_ns', 'cx', 'cy', 'age', 'glm_1m', 'glm_10m', 'scored', 'recent_merge', 'p_raw', 'p', 'alert',
                    'abi_age_min'] + list(self.M['feats'])
            self.rows.append(L[[c for c in dict.fromkeys(keep) if c in L]])
        doc = dict(minute=m.isoformat(), built=pd.Timestamp.now(tz='UTC').isoformat(timespec='seconds'), threshold=self.M['thr'],
                   objects=objs, alerts=sum(o['alert'] for o in objs))
        (self.out / 'latest.tmp').write_text(json.dumps(doc)); os.replace(self.out / 'latest.tmp', self.out / 'latest.json')
        al = [o['id'] for o in objs if o['alert']]
        pmax = max([o['p'] for o in objs if o['p'] is not None], default=None)
        print(f'{m:%Y-%m-%d %H:%M} UTC | window {nwin:4d} min | objects {len(objs):3d} | max p '
              f'{"-" if pmax is None else f"{pmax:.2f}"} | ALERT {al if al else "-"} | {secs:.1f} s', flush=True)

    def save(self):
        if self.rows:
            self.pd.concat(self.rows, ignore_index=True).to_parquet(self.out / 'minutes.parquet', index=False)


# ------------------------------------------------------------------------------------------------ publishing
class Publisher:
    """Every scored minute: live.json for the live page (build_live_view.build) -> Cloudflare R2 (r2.py).
    Runs in a background thread; a minute is skipped while the previous upload is still going, so scoring never waits."""
    def __init__(self, E, hours=6, label='Live run'):
        import concurrent.futures as cf
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import build_live_view as BLV
        import r2
        self.E, self.BLV, self.r2, self.hours, self.label = E, BLV, r2, hours, label
        self.pool, self.busy, self.start, self.ok, self.last_err, self.announced = cf.ThreadPoolExecutor(1), None, None, 0, None, False
        if r2.settings() is None:
            raise SystemExit('--publish: Cloudflare R2 is not set up. Run: bash ~/models/live/live.sh setup-r2')
        r2.put_page()
        print(f'publishing to {r2.public_url()}index.html', flush=True)

    def _push(self, L, t0, t1, running):
        doc = self.BLV.build(L, t0, t1, label=self.label, hours=self.hours, running=running, flashes=getattr(self.E, 'flashes', None))
        self.r2.put('live.json', json.dumps(doc, separators=(',', ':')).encode(), 'application/json')
        self.ok += 1

    def _check(self):                                    # main thread (the runner hides pipeline prints, other threads' too)
        if self.ok and not self.announced:
            print(f'  page updated (first upload); it now updates every minute', flush=True); self.announced = True
        if self.busy is not None and self.busy.done() and self.busy.exception() is not None:   # noqa: E501
            e = repr(self.busy.exception())[:300]
            if e != self.last_err:                       # report each new kind of failure once
                print(f'  publishing failed: {e}', flush=True); self.last_err = e
        elif self.busy is not None and self.busy.done():
            self.last_err = None

    def minute(self, m):
        """m: the minute just scored"""
        if self.start is None:
            self.start = m
        self._check()
        if self.busy is not None and not self.busy.done():
            return
        L = self.E.pd.concat(self.E.rows, ignore_index=True) if self.E.rows else None
        self.busy = self.pool.submit(self._push, L, self.start.value, m.value, True)

    def final(self, m):
        """last upload, marked as stopped"""
        if self.start is None:
            return
        if self.busy is not None:
            try:
                self.busy.result(timeout=120)
            except Exception:
                pass
        try:
            L = self.E.pd.concat(self.E.rows, ignore_index=True) if self.E.rows else None
            self._push(L, self.start.value, m.value, False); print('  page marked as stopped', flush=True)
        except Exception as e:
            print(f'  final publish failed: {e!r}'[:300], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source', choices=['aws', 'archive'])
    ap.add_argument('--work', default='~/live_work'); ap.add_argument('--out', default='~/live_out')
    ap.add_argument('--model', default=str(Path(__file__).resolve().parent / 'surge_model.joblib'))
    ap.add_argument('--start'); ap.add_argument('--end'); ap.add_argument('--raw-glm'); ap.add_argument('--raw-abi')
    ap.add_argument('--abi-timing', choices=['batch', 'live'], default='live'); ap.add_argument('--abi-latency', type=float, default=600)
    ap.add_argument('--warmup-h', type=float, default=3, help='archive: hours replayed before --start (not reported)')
    ap.add_argument('--minutes', type=int, default=0, help='aws: stop after this many minutes (0 = run forever)')
    ap.add_argument('--warmup-live-h', type=int, default=3, help='aws: hours of GLM files read at start (storm history)')
    ap.add_argument('--publish', action='store_true', help='upload the live page and its data to Cloudflare R2 every minute (r2.py)')
    ap.add_argument('--publish-hours', type=float, default=6, help='hours of the run shown on the live page')
    a = ap.parse_args()
    work = Path(a.work).expanduser()
    if work.exists():
        shutil.rmtree(work / 'raw', ignore_errors=True)                 # a fresh start; the window is rebuilt from data
    setup(work)
    E = Engine(a.model, Path(a.out).expanduser())
    np, pd = E.np, E.pd
    P = Publisher(E, a.publish_hours) if a.publish else None
    GRACE = pd.Timedelta(seconds=40)                                     # GLM files of minute m are in by m + 1 min + ~30 s
    if a.source == 'archive':
        t0, t1 = pd.Timestamp(a.start, tz='UTC'), pd.Timestamp(a.end, tz='UTC')
        w0 = t0 - pd.Timedelta(hours=a.warmup_h)
        S = ArchiveSource(E.C, pd, np, Path(a.raw_glm).expanduser(), Path(a.raw_abi).expanduser(), w0, t1, a.abi_timing, a.abi_latency)
        now, m = w0, t0
        while m < t1:
            now += pd.Timedelta(seconds=20)
            S.poll(now, E.store)
            while m < t1 and now >= m + pd.Timedelta(minutes=1) + GRACE:
                E.step(m)
                if P:
                    P.minute(m)
                m += pd.Timedelta(minutes=1)
                if m.minute == 0:
                    E.store.prune(m - pd.Timedelta(hours=26)); E.save()
        E.save()
        if P:
            P.final(m - pd.Timedelta(minutes=1))
    else:
        S = AWSSource(E.C, pd, E.G, E.A)
        now = pd.Timestamp.now(tz='UTC')
        import signal
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))   # stop -> save and exit
        print(f'warming up: last {a.warmup_live_h} h of GLM files...', flush=True)
        try:
            for h in [now.floor('h') - pd.Timedelta(hours=k) for k in range(a.warmup_live_h, 0, -1)]:
                keys = E.G.list_keys(f'GLM-L2-LCFA/{h:%Y}/{h:%j}/{h:%H}/', E.C.aws(h))
                for info, fl, gr, ev in S.pool.map(lambda k: E.G._process_file(k, E.C.aws(h)), keys):
                    E.store.add(info, fl, gr, ev)
                S.seen |= set(keys)
        except KeyboardInterrupt:
            print('stopped during warm-up', flush=True)
            S.pool.shutdown(wait=False, cancel_futures=True)
            os._exit(0)                                  # worker threads may still be downloading: leave now
        m = (pd.Timestamp.now(tz='UTC') - pd.Timedelta(minutes=1) - GRACE).floor('min')
        done = 0
        print(f'running: scoring every minute from {m:%H:%M} UTC' + (f', stopping after {a.minutes} min' if a.minutes else ''), flush=True)
        try:
            while not a.minutes or done < a.minutes:
                now = pd.Timestamp.now(tz='UTC')
                try:
                    S.poll(now, E.store)
                    while now >= m + pd.Timedelta(minutes=1) + GRACE:
                        E.step(m)
                        if P:
                            P.minute(m)
                        m += pd.Timedelta(minutes=1); done += 1
                        if m.minute % 5 == 0:                    # minutes.parquet every 5 min (the viewer's Live tab reads it)
                            E.save()
                        if m.minute == 0:
                            E.store.prune(m - pd.Timedelta(hours=26))
                except Exception as e:                           # keep running through a bad file or network error
                    print(f'  error at {m:%H:%M}: {e!r}'[:300], flush=True)
                    m += pd.Timedelta(minutes=1) if now >= m + pd.Timedelta(minutes=3) else pd.Timedelta(0)
                time.sleep(max(1.0, 20 - (pd.Timestamp.now(tz='UTC') - now).total_seconds()))
        except KeyboardInterrupt:
            print('stopped', flush=True)
        finally:
            E.save()
            if P:
                P.final(m - pd.Timedelta(minutes=1))


if __name__ == '__main__':
    main()

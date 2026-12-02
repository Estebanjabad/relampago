"""Echo depth above the flashes on ALL radar-covered storms (the 2026-11-24 test had 6 storms).

Per RMA1 volume (10 min ending at the volume end, LMA-active cells dilated 1 cell for parallax):
  depth = LMA-weighted 30-dBZ top over the flash cells - median LMA flash altitude (ctr_alt).
Also radar-only stand-ins for flash altitude: 40-dBZ top, 30-minus-40 dBZ top, top30 above -40 C.
Scored against log(LMA/GLM) and the final model's log error (pred/LMA), pooled, per storm day and within storm.

python -P models/phase0/echo_depth_all.py [preds file] [column]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import relampago_lib as R      # noqa: E402
import relampago_radar as RR   # noqa: E402

PRED = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('abl_simple5_hdr.parquet', 'combined')
SPLIT_H = 12                   # storm day starts 12 UTC (09 local), so 01-08 and 01-09 are separate days


def nbmax(a):
    nb = np.full_like(a, np.nan)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nb = np.fmax(nb, np.roll(np.roll(a, dy, 0), dx, 1))
    return nb


def main():
    z = RR.load_cache()
    glm, lma = R.load_flashes()
    p = pd.read_parquet(ROOT / 'models' / 'preds' / PRED[0]).set_index('time')[PRED[1]]
    p.index = pd.to_datetime(p.index, utc=True)
    T = pd.read_parquet(ROOT / 'models' / 'cache' / 'paper' / 'minute_table.parquet')
    covered = set(pd.to_datetime(T.time, utc=True))
    grp = pd.Series(T.cv_group.to_numpy(), index=pd.to_datetime(T.time, utc=True))
    ly, lx = R._xy_cell(lma.ctr_lat, lma.ctr_lon)
    lt = lma.time.astype('int64').to_numpy(); gt = glm.time.astype('int64').to_numpy()
    alt = lma.ctr_alt.to_numpy() / (1000 if lma.ctr_alt.median() > 100 else 1)
    rows = []
    for i, te in enumerate(pd.to_datetime(z['times'], utc=True)):
        t0 = te - pd.Timedelta(minutes=10)
        mins = pd.date_range(t0.ceil('min'), te.floor('min'), freq='1min', inclusive='left')
        if not mins.size or not all(m in covered for m in mins):
            continue
        sl = (lt >= t0.value) & (lt < te.value)
        if sl.sum() < 20:
            continue
        cnt = np.zeros((R.NB, R.NB)); np.add.at(cnt, (ly[sl], lx[sl]), 1)
        ok30 = (cnt > 0) & np.isfinite(nbmax(z['top30_km'][i]))
        if cnt[ok30].sum() < 0.5 * sl.sum():
            continue                                    # most flashes outside radar coverage
        w = lambda a: np.average(nbmax(a)[ok30 & np.isfinite(nbmax(a))], weights=cnt[ok30 & np.isfinite(nbmax(a))]) \
            if (ok30 & np.isfinite(nbmax(a))).any() else np.nan
        rows.append({'time': te, 'group': grp.get(mins[0]), 'day': (te - pd.Timedelta(hours=SPLIT_H)).strftime('%m-%d'),
                     'lma': int(sl.sum()), 'glm': int(((gt >= t0.value) & (gt < te.value)).sum()),
                     'pred': float(p.reindex(mins).sum()), 'flash_alt': float(np.median(alt[sl])),
                     'top30': w(z['top30_km'][i]), 'top40': w(z['top40_km'][i]), 'h40': z['iso'][i][3]})
    V = pd.DataFrame(rows).dropna(subset=['top30'])
    V['depth'] = V.top30 - V.flash_alt
    V['top30_m40'] = V.top30 - V.h40
    V['top30_minus_40'] = V.top30 - V.top40
    V['log_ratio'] = np.log(V.lma / V.glm.clip(lower=1))
    V['log_err'] = np.log(V.pred.clip(lower=1) / V.lma)
    V.to_parquet(ROOT / 'models' / 'phase0' / 'echo_depth_volumes.parquet')
    cols = ['depth', 'flash_alt', 'top30', 'top40', 'top30_m40', 'top30_minus_40']
    pd.set_option('display.width', 200)
    print(f'{len(V)} volumes, {V.day.nunique()} storm days, {V.lma.sum()} LMA flashes; preds {PRED}')
    S = V.groupby('day').apply(lambda x: pd.Series({'vols': len(x), 'lma': x.lma.sum(),
        'lma/glm': x.lma.sum() / max(1, x.glm.sum()), 'pred/lma': x.pred.sum() / x.lma.sum(),
        **{c: np.average(x[c].fillna(x[c].mean()), weights=x.lma) for c in cols}}), include_groups=False)
    S = S[S.lma >= 500]
    print(S.sort_values('pred/lma').round(2).to_string())
    S['log_err'] = np.log(S['pred/lma']); S['log_ratio'] = np.log(S['lma/glm'])
    print(f'\nstorm-day Spearman ({len(S)} days with >= 500 LMA):')
    print(S[cols + ['log_ratio', 'log_err']].corr('spearman')[['log_ratio', 'log_err']].loc[cols].round(2).to_string())
    print('\nvolume-level Spearman, pooled:')
    print(V[cols + ['log_ratio', 'log_err']].corr('spearman')[['log_ratio', 'log_err']].loc[cols].round(2).to_string())
    D = V.copy()
    for c in cols + ['log_err', 'log_ratio']:
        D[c] = D[c] - D.groupby('day')[c].transform('mean')
    print('\nwithin storm day (demeaned) Spearman:')
    print(D[cols + ['log_ratio', 'log_err']].corr('spearman')[['log_ratio', 'log_err']].loc[cols].round(2).to_string())
    print('\nradar stand-ins for flash altitude (Spearman with flash_alt): pooled / storm-day')
    print(pd.DataFrame({'pooled': V[cols].corr('spearman')['flash_alt'], 'storm_day': S[cols].corr('spearman')['flash_alt']}).round(2).to_string())


if __name__ == '__main__':
    main()

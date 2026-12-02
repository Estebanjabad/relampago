"""Do radar echo tops explain the GLM-dim storms (high LMA/GLM, model under-prediction)?

Per RMA1 volume: LMA, GLM and model-predicted flashes in the 10 min ending at the volume end, and echo tops over
the lightning footprint (cells with LMA flashes, dilated by one 5-km cell to absorb GLM/radar parallax).
Per storm day: LMA-weighted echo tops, LMA/GLM and pred/LMA. Also pooled volume-level correlations.

python -P models/phase0/radar_echotop_test.py          (processes any new tars in ~/rma1/<day>/ first)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import relampago_lib as R      # noqa: E402
import relampago_radar as RR   # noqa: E402

PRED = ('cand_A_4_added5.parquet', 'pred')        # it16b


def dilate(m):
    out = m.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def main():
    RR.process_all()
    z = RR.load_cache()
    glm, lma = R.load_flashes()
    p = pd.read_parquet(ROOT / 'models' / 'preds' / PRED[0]).set_index('time')[PRED[1]]
    p.index = pd.to_datetime(p.index, utc=True)
    T = pd.read_parquet(ROOT / 'models' / 'cache' / 'drop' / 'minute_table.parquet')
    covered = set(pd.to_datetime(T.time, utc=True))
    ly, lx = R._xy_cell(lma.ctr_lat, lma.ctr_lon)
    lt = lma.time.astype('int64').to_numpy()
    gt = glm.time.astype('int64').to_numpy()
    rows = []
    for i, te in enumerate(pd.to_datetime(z['times'], utc=True)):
        t0 = te - pd.Timedelta(minutes=10)
        mins = pd.date_range(t0.ceil('min'), te.floor('min'), freq='1min', inclusive='left')
        if not mins.size or not all(m in covered for m in mins):      # skip outages / LMA dropouts
            continue
        sl = (lt >= t0.value) & (lt < te.value)
        n_lma = int(sl.sum())
        if n_lma < 20:
            continue
        cnt = np.zeros((R.NB, R.NB)); np.add.at(cnt, (ly[sl], lx[sl]), 1)
        fp = dilate(cnt > 0)
        top30, top40 = z['top30_km'][i], z['top40_km'][i]
        w = dilate(cnt > 0) * 0 + cnt      # LMA weight per cell (only where flashes are)
        def wmean(a):
            # each flash cell takes the max echo top in its 3x3 neighbourhood
            nb = np.full_like(a, np.nan)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = np.fmax(nb, np.roll(np.roll(a, dy, 0), dx, 1))
            ok = (w > 0) & np.isfinite(nb)
            return np.average(nb[ok], weights=w[ok]) if ok.any() else np.nan
        rows.append({'time': te, 'day': (te - pd.Timedelta(hours=R.DAY_START_UTC_HOUR)).strftime('%m-%d'),
                     'lma': n_lma,
                     'glm': int(((gt >= t0.value) & (gt < te.value)).sum()),
                     'pred': float(p.reindex(mins).sum()),
                     'top30_w': wmean(top30), 'top40_w': wmean(top40),
                     'top30_max': np.nanmax(np.where(fp, top30, np.nan)) if np.isfinite(top30[fp]).any() else np.nan,
                     'h0': z['iso'][i][0], 'h40': z['iso'][i][3]})
    V = pd.DataFrame(rows)
    V['above_m40'] = V.top30_w - V.h40          # 30-dBZ top relative to the -40 C level
    V['log_ratio'] = np.log(V.lma / V.glm.clip(lower=1))
    V['log_err'] = np.log(V.pred.clip(lower=1) / V.lma)
    S = V.groupby('day').apply(lambda x: pd.Series({
        'volumes': len(x), 'lma': x.lma.sum(), 'lma/glm': x.lma.sum() / max(1, x.glm.sum()),
        'pred/lma': x.pred.sum() / x.lma.sum(),
        'top30_w': np.average(x.top30_w.fillna(x.top30_w.mean()), weights=x.lma),
        'top40_w': np.average(x.top40_w.fillna(x.top40_w.mean()), weights=x.lma),
        'top30_above_m40': np.average(x.above_m40.fillna(x.above_m40.mean()), weights=x.lma),
        'top30_max': x.top30_max.max()}), include_groups=False)
    pd.set_option('display.width', 200)
    print(S.sort_values('pred/lma').round(2).to_string())
    print('\nvolume-level Spearman (all storms pooled):')
    print(V[['log_ratio', 'log_err', 'top30_w', 'top40_w', 'above_m40', 'top30_max']].corr('spearman')
          [['log_ratio', 'log_err']].round(2).to_string())
    print('\nwithin-storm (demeaned per day) Spearman with log_err:')
    D = V.copy()
    for c in ['log_err', 'top30_w', 'top40_w', 'above_m40']:
        D[c] = D[c] - D.groupby('day')[c].transform('mean')
    print(D[['log_err', 'top30_w', 'top40_w', 'above_m40']].corr('spearman')['log_err'].round(2).to_string())
    V.to_parquet(ROOT / 'models' / 'phase0' / 'radar_echotop_volumes.parquet')


if __name__ == '__main__':
    main()

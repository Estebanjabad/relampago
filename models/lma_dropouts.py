"""Flag short LMA station dropouts as unreliable truth (like the LMA outages of the cleaning notebook).

Signature, from the network only (never from LMA flash counts, so the flag cannot select 'hard' minutes):
  r7    = share of VHF sources heard by >= 7 stations, relative to the median of the files within +-2 h
          (collapses when a station drops out, but also when the storm is far from the network)
  dvis  = mean participation of the visible working stations minus its median over NORMAL files (r7 > 0.8) within +-2 h
          (rises in a dropout, because the remaining stations must hear every located source; falls for a distant storm)
  flag  = r7 <= R7_MAX and dvis >= DVIS_MIN, for 10-min files with >= 3000 sources.
Check (2026-11-24): flagged files are over-predicted by it14 x1.25 at the median (others x1.01); the strict variant
(r7 <= 0.6, dvis >= 0.05 vs all neighbours) gives 19 files at x1.8. 01-25 20:00 and 21:10-21:30 (Lang 2020 suppl. Fig. S1) are flagged.

python -P models/lma_dropouts.py   -> data_clean/lma_unreliable_periods_dropouts.csv (original periods + dropout rows)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R7_MAX, DVIS_MIN, MIN_SRC = 0.6, 0.03, 3000


def scan():
    S = pd.read_parquet(ROOT / 'models' / 'cache' / 'lma_stations.parquet').sort_values('start').reset_index(drop=True)
    S['start'] = pd.to_datetime(S.start, utc=True)
    H = S[[f'src_st{k}' for k in range(6, 12)]].to_numpy(float); n = H.sum(1)
    S['s7'] = np.where(n > 0, 1 - H[:, 0] / np.maximum(n, 1), np.nan)
    V = S[[f'vis{b}_share' for b in range(7)]].to_numpy(float); act = V >= 0.3
    S['vis_mean'] = np.where(act.sum(1) > 0, (V * act).sum(1) / np.maximum(act.sum(1), 1), np.nan)
    t = S.start.astype('int64').to_numpy(); idx = np.arange(len(S)); big = (S.n_src >= MIN_SRC).to_numpy()

    def base(v, ok_ref):
        b = np.full(len(S), np.nan)
        for i in np.flatnonzero(big):
            sel = (np.abs(t - t[i]) <= 7200e9) & (idx != i) & ok_ref & np.isfinite(v)
            if sel.sum() >= 3:
                b[i] = np.median(v[sel])
        return b
    S['r7'] = S.s7 / base(S.s7.to_numpy(), big)
    S['dvis'] = S.vis_mean - base(S.vis_mean.to_numpy(), big & (S.r7 > 0.8).to_numpy())
    S['dropout'] = big & (S.r7 <= R7_MAX).to_numpy() & (S.dvis >= DVIS_MIN).to_numpy()
    return S


def main():
    S = scan()
    d = S[S.dropout]
    rows = pd.DataFrame({'status': 'unreliable', 'start': d.start.astype(str), 'end': (d.start + pd.Timedelta(minutes=10)).astype(str),
                         'glm_flashes': 0, 'lma_flashes': 0,
                         'reason': [f'LMA station dropout (share of sources seen by >=7 stations x{r:.2f} of local, '
                                    f'station participation +{v:.2f})' for r, v in zip(d.r7, d.dvis)]})
    per = pd.read_csv(ROOT / 'data_clean' / 'lma_unreliable_periods.csv')
    out = pd.concat([per, rows], ignore_index=True)
    out.to_csv(ROOT / 'data_clean' / 'lma_unreliable_periods_dropouts.csv', index=False)
    S[['start', 'n_src', 's7', 'r7', 'vis_mean', 'dvis', 'dropout']].to_parquet(ROOT / 'models' / 'cache' / 'lma_dropout_scan.parquet')
    print(f'{len(d)} dropout files flagged on {d.start.dt.date.nunique()} days -> data_clean/lma_unreliable_periods_dropouts.csv')
    print(d.groupby(d.start.dt.date).start.agg(['size', 'min', 'max']).to_string())


if __name__ == '__main__':
    main()

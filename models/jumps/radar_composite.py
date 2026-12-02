"""Radar vs lightning timing around lasting radar-tracked jumps (rad2s), against matched controls.

For each jump (cell c, time tj) and for a control (another radar-cell minute with LMA 2-min rate within x0.8-1.25 of the
jump's, 13-min history, no jump of that cell within +-20 min, chosen at random, seed 0): every quantity in 8-min lag bins
from -40 to +16 min (radar: volumes whose mid-time falls in the bin; LMA/GLM: mean flashes/min in the bin), as change
from the earliest bin in -40..-24 that has data (log1p change; echo tops and Z in km / dB). Median over events, and the
jump-minus-control difference with a bootstrap 90% interval. Output models/cache/jumps/radar/composite.json + .png.
Run: python -P models/jumps/radar_composite.py
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import relampago_lib as R
import cluster_compare as CC, grid_jumps as GJ, radar_compare as RCmp
from radar_lead import per_minute_counts, window_mean, RAD, TOPS, OUT

MIN = 60_000_000_000
LAGS = np.arange(-40, 24, 8)


def curves(events, Lc, Gc, Pc, names):
    out = {n: [] for n in names}
    for c, t in events:
        for n in names:
            if n in ('LMA', 'GLM'):
                v = np.array([window_mean(Lc if n == 'LMA' else Gc, np.array([c]), t, int(l), int(l) + 8)[0] for l in LAGS])
            else:
                if c not in Pc.index:
                    out[n].append(np.full(len(LAGS), np.nan)); continue
                pc = Pc.loc[[c]]; dt = (pc.time_ns.to_numpy() - t) / MIN; x = pc[n].to_numpy()
                v = np.array([np.nanmean(x[(dt >= l) & (dt < l + 8)]) if ((dt >= l) & (dt < l + 8)).any() else np.nan for l in LAGS])
            f = (lambda u: u) if n in TOPS else np.log1p
            fv = f(v); early = np.flatnonzero((LAGS <= -24) & np.isfinite(fv))
            out[n].append(fv - fv[early[0]] if len(early) else np.full(len(LAGS), np.nan))
    return {n: np.array(a) for n, a in out.items()}


def main():
    P = pd.read_parquet(OUT / 'cell_props.parquet')
    for c in ('top30_km', 'top40_km'):
        P.loc[P[c] > 20, c] = np.nan
    Pc = P.set_index('cell').sort_index()
    vt, labs, C = RCmp.volumes(); CC.load()
    minutes = CC.DATA['minutes']; mv = GJ.storm_motion(minutes)
    lt, lx, ly = CC.DATA['lma']; gt, gx, gy = CC.DATA['glm']
    l_rc, _ = RCmp.radar_cell_of(lt, lx, ly, vt, labs, C, minutes, mv, 4)
    g_rc, _ = RCmp.radar_cell_of(gt, gx, gy, vt, labs, C, minutes, mv, 4)
    g_rc[np.hypot(gx, gy) > R.RADIUS_KM] = -9
    Lc, Gc = per_minute_counts(lt, l_rc), per_minute_counts(gt, g_rc)
    T = pd.read_parquet(OUT / 'truth_rad2s.parquet'); T2 = pd.read_parquet(OUT / 'truth_rad2.parquet')
    S = pd.read_parquet(OUT / 'radar_series.parquet')
    S = S[S.hist_ok & S.r2.notna()]
    jt = T2.groupby('cell').time_ns.apply(np.array).to_dict()
    near = np.array([(jt.get(c) is not None) and bool((np.abs(jt[c] - t) <= 20 * MIN).any()) for c, t in zip(S.cell, S.time_ns)])
    Sc = S[~near]
    rng = np.random.default_rng(0)
    ctrl = []
    r2j = S.set_index(['cell', 'time_ns']).r2.reindex(pd.MultiIndex.from_arrays([T.cell, T.time_ns])).to_numpy()
    for c, t, r in zip(T.cell, T.time_ns, r2j):
        cand = Sc[(Sc.cell != c) & Sc.r2.between(0.8 * r, 1.25 * r)] if np.isfinite(r) else Sc.iloc[:0]
        if len(cand):
            k = cand.iloc[rng.integers(len(cand))]; ctrl.append((int(k.cell), int(k.time_ns)))
    names = ['LMA', 'GLM'] + RAD
    J = curves(list(zip(T.cell, T.time_ns)), Lc, Gc, Pc, names)
    K = curves(ctrl, Lc, Gc, Pc, names)
    out = {'lags_bin_start_min': LAGS.tolist(), 'n_jumps': len(T), 'n_controls': len(ctrl), 'q': {}}
    print('bins start', LAGS.tolist())
    for n in names:
        a, b = J[n], K[n]
        mj, mk = np.nanmedian(a, 0), np.nanmedian(b, 0)
        boot = []
        for _ in range(500):
            ia, ib = rng.integers(len(a), size=len(a)), rng.integers(len(b), size=len(b))
            boot.append(np.nanmedian(a[ia], 0) - np.nanmedian(b[ib], 0))
        lo, hi = np.nanpercentile(boot, [5, 95], axis=0)
        nj = int(np.isfinite(a).any(1).sum()); nk = int(np.isfinite(b).any(1).sum())
        out['q'][n] = dict(jump=np.round(mj, 3).tolist(), control=np.round(mk, 3).tolist(), diff_lo=np.round(lo, 3).tolist(),
                           diff_hi=np.round(hi, 3).tolist(), n_jump=nj, n_control=nk)
        sig = ''.join('+' if l > 0 else ('-' if h < 0 else '.') for l, h in zip(lo, hi))
        print(f'{n:14s} jumps {nj:3d} ctrl {nk:3d} | jump {np.round(mj, 2).tolist()} | ctrl {np.round(mk, 2).tolist()} | diff>0 {sig}')
    (OUT / 'composite.json').write_text(json.dumps(out, indent=1, default=float))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    show = ['LMA', 'GLM', 'zdrcol_km3', 'kdpcol_km3', 'vol35_m10_km3', 'vol40_m10_km3', 'ice_mass_kg', 'top40_km']
    fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    for ax, n in zip(axs.ravel(), show):
        q = out['q'][n]; x = LAGS + 4
        ax.plot(x, q['jump'], 'r-o', ms=3, label=f'jumps ({q["n_jump"]})'); ax.plot(x, q['control'], 'k-o', ms=3, label=f'controls ({q["n_control"]})')
        ax.axvline(0, color='r', ls=':'); ax.axhline(0, color='0.8'); ax.set_title(n, fontsize=10); ax.legend(fontsize=7)
    for ax in axs[1]: ax.set_xlabel('min from jump (bin centre)')
    plt.tight_layout(); plt.savefig(OUT / 'composite.png', dpi=80)


if __name__ == '__main__':
    main()

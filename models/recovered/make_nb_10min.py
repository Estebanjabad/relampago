"""NUEVO_filled.ipynb -> NUEVO_10min[_solar].ipynb: 10-min windows on a fixed grid, decoupled from ABI scans.
Usage: python make_nb_10min.py <out.ipynb> <out_dir> <solar 0|1>"""
import json, sys

out_path, out_dir, solar = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
nb = json.load(open('/home/ejabad/NUEVO_filled.ipynb'))


def rep(s, old, new, count=1):
    assert s.count(old) >= 1, f'not found: {old[:70]!r}'
    return s.replace(old, new) if count == 0 else s.replace(old, new, count)


for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    s = ''.join(c['source'])
    c['outputs'] = []
    c['execution_count'] = None
    if "HALF_WINDOW = pd.Timedelta(minutes=7.5)" in s:
        s = rep(s, "HALF_WINDOW = pd.Timedelta(minutes=7.5)", "HALF_WINDOW = pd.Timedelta(minutes=5)   # 10-min windows on a fixed grid\nMAX_ABI_AGE_MIN = 20")
        s = rep(s, "OUT_DIR = Path('results_nuevo_filled')", f"OUT_DIR = Path('{out_dir}')")
    if "print('ABI scans needed:', len(times))" in s:
        s += """
# 10-min windows on a fixed grid (centres at :05, :15, ...), independent of the ABI scan times
win_times = pd.DatetimeIndex(np.concatenate([pd.date_range(a.ceil('10min') + HALF_WINDOW, b - HALF_WINDOW, freq='10min').asi8
                                              for a, b in coverage])).tz_localize('UTC').as_unit('ns')
print('10-min windows:', len(win_times))
"""
    if "idx = np.searchsorted(cache['times'], times.asi8)" in s:
        s = rep(s, """idx = np.searchsorted(cache['times'], times.asi8)
assert (cache['times'][idx] == times.asi8).all(), 'Cache is missing scans; rerun the cache cell.'
base = {f: cache[f][idx] for f in FIELDS}
n_all = len(times)
""", """# each window uses the latest ABI scan at or before its centre (<= MAX_ABI_AGE_MIN old); deltas vs the scan before
ct = cache['times']
ct_ok = ct[cache['n_valid'].sum(axis=(1, 2)) > 0]
pos = np.searchsorted(ct_ok, win_times.asi8, side='right') - 1
age_min = (win_times.asi8 - ct_ok[np.clip(pos, 0, None)]) / 6e10
has_scan = (pos >= 0) & (age_min <= MAX_ABI_AGE_MIN)
times = win_times[has_scan]; pos = pos[has_scan]; age_min = age_min[has_scan]
idx = np.searchsorted(ct, ct_ok[pos])
prev_gap = np.where(pos > 0, (ct_ok[pos] - ct_ok[np.clip(pos - 1, 0, None)]) / 6e10, np.nan)
prev_ok_all = (pos > 0) & (prev_gap >= 9) & (prev_gap <= 20)
idx_prev = np.searchsorted(ct, ct_ok[np.clip(pos - 1, 0, None)])
print(f'windows with an ABI scan <= {MAX_ABI_AGE_MIN} min old: {has_scan.sum()} of {len(has_scan)}; with a previous scan for deltas: {prev_ok_all.mean():.3f}')
base = {f: cache[f][idx] for f in FIELDS}
base_prev = {f: cache[f][idx_prev] for f in FIELDS}
n_all = len(times)
""")
        s = rep(s, "base = {f: a[ok] for f, a in base.items()}",
                "base = {f: a[ok] for f, a in base.items()}\nbase_prev = {f: a[ok] for f, a in base_prev.items()}\nprev_ok = prev_ok_all[ok]")
        s = rep(s, "df = pd.DataFrame({'datetime': times})", "df = pd.DataFrame({'datetime': times})\ndf['abi_age_min'] = age_min")
        s = rep(s, "df['lag_ok'] = dt_min.between(12, 18)", "df['lag_ok'] = dt_min.between(8, 12)")
        if solar:
            s += "\nimport sys; sys.path.insert(0, '/home/ejabad'); import relampago_lib as _R\ndf['solar_zenith'] = _R.solar_zenith_deg(df.datetime).to_numpy(float) if hasattr(_R.solar_zenith_deg(df.datetime.iloc[:2]), 'to_numpy') else _R.solar_zenith_deg(df.datetime)\n"
    if "NUEVO_FEATURES = REF_FEATURES + NEW_FEATURES" in s:
        s = rep(s, "'reg_groups', 'reg_cold40_frac', 'reg_ncell_glm', 'reg_cold60_frac', 'reg_glm_lag2']",
                "'reg_groups', 'reg_cold40_frac', 'reg_ncell_glm', 'reg_cold60_frac', 'reg_glm_lag2', 'abi_age_min'"
                + (", 'solar_zenith'" if solar else '') + "]")
        s = rep(s, "lag_ok = (dt_prev >= 12) & (dt_prev <= 18)", "lag_ok = (dt_prev >= 8) & (dt_prev <= 12)")
        s = rep(s, """    G['d_min_tb'] = mintb - lag(mintb); G['d_mean_tb'] = meantb - lag(meantb)
    G['d_cold40'] = G['cold40_frac'] - lag(G['cold40_frac']); G['d_cold60'] = G['cold60_frac'] - lag(G['cold60_frac'])
    G['d_nb3_min_tb'] = nb3min - lag(nb3min)""",
                """    # ABI changes vs the previous scan (windows are no longer one per scan)
    pmask = ~prev_ok[:, None, None]
    nvp = csum(base_prev['n_valid']).astype(float)
    mintb_p = cmin(base_prev['min_tb']); meantb_p = safe_div(csum(base_prev['sum_tb'].astype(np.float64)), nvp)
    c40p = safe_div(csum(base_prev['n_le_40']).astype(float), nvp); c60p = safe_div(csum(base_prev['n_le_60']).astype(float), nvp)
    nb3min_p = nbk(mintb_p, np.fmin, np.nan, 3)
    def dl(a, b): o = a - b; o[np.broadcast_to(pmask, o.shape)] = np.nan; return o
    G['d_min_tb'] = dl(mintb, mintb_p); G['d_mean_tb'] = dl(meantb, meantb_p)
    G['d_cold40'] = dl(G['cold40_frac'], c40p); G['d_cold60'] = dl(G['cold60_frac'], c60p)
    G['d_nb3_min_tb'] = dl(nb3min, nb3min_p)""")
        s = rep(s, "           'reg_glm_lag2': lag(regc[:, None, None], 2)[:, 0, 0]}",
                "           'reg_glm_lag2': lag(regc[:, None, None], 2)[:, 0, 0], 'abi_age_min': df.abi_age_min.to_numpy(float)"
                + (", 'solar_zenith': df.solar_zenith.to_numpy(float)" if solar else '') + "}")
    s = s.replace("flashes / cell / 15 min", "flashes / cell / 10 min").replace("LMA flashes / 15 min", "LMA flashes / 10 min")
    c['source'] = s
json.dump(nb, open(out_path, 'w'), indent=1)
print('written', out_path)

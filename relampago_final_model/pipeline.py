"""RELAMPAGO final model, from the raw archive files to LMA flash-rate estimates.

    python pipeline.py download  [--days ...]      GLM + ABI from NOAA's AWS archive; LMA from NASA GHRC (Earthdata login)
    python pipeline.py build     [--days ...]      raw files -> work/tables/{minutes,objects}.parquet
    python pipeline.py cv                          leave-one-storm-group-out scores (reproduces the thesis numbers)
    python pipeline.py train                       fit on all built days -> work/models/final_model.joblib
    python pipeline.py train --tables package      fit on the thesis tables shipped in data/ (no download needed)
    python pipeline.py predict   --days ... [--no-lma] [--model PATH]   estimates for any days -> work/predictions/
    python pipeline.py all                         download + build + cv + train for the thesis days

Days: --days takes dates (2019-01-08), ranges (2019-01-01:2019-01-31) or a CSV with a 'day' column. Default: the 42
thesis days in config/days_thesis.csv. Everything goes under ./work (or $RELAMPAGO_WORK).
--no-lma (predict): build the tables from GLM + ABI only, for days without LMA data. The LMA network-size inputs are then
set to the full network (10 stations), so the estimate is what a complete LMA would have counted.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relampago import config as C  # noqa: E402


def parse_days(spec):
    if not spec:
        spec = [str(C.CONFIG / 'days_thesis.csv')]
    days = []
    for s in spec:
        if s.endswith('.csv'):
            days += pd.read_csv(s).day.tolist()
        elif ':' in s:
            a, b = s.split(':')
            days += [d.strftime('%Y-%m-%d') for d in pd.date_range(a, b, freq='D')]
        else:
            days.append(s)
    return sorted({pd.Timestamp(d).normalize() for d in days})


def unreliable_periods(glm, lma, detect):
    f = C.CONFIG / 'lma_unreliable_periods.csv'
    bad = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=['status', 'start', 'end'])
    for c in ('start', 'end'):
        bad[c] = pd.to_datetime(bad[c], utc=True, format='mixed')
    if detect and lma is not None:
        from relampago import lma as L
        bad = pd.concat([bad, L.detect_outages(glm, lma)], ignore_index=True)
    return bad


def tables_dir(name):
    d = C.TABLES / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_download(a):
    from relampago import abi, glm, lma
    days = parse_days(a.days)
    print(f'{len(days)} days: {days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d}', flush=True)
    if not a.no_lma:
        print('LMA (NASA GHRC):', flush=True); lma.download(days)
    print('GLM (NOAA AWS):', flush=True); glm.download(days, a.workers)
    print('ABI (NOAA AWS):', flush=True); abi.download(days, a.workers)


def cmd_build(a, use_lma=True, name='train'):
    from relampago import abi as A
    from relampago import glm as G
    from relampago import lma as L
    from relampago import tables
    days = parse_days(a.days)
    bad = None
    if use_lma:
        g = G.clean_flashes(days); l_, _, _ = L.load(days)
        bad = unreliable_periods(g, l_, a.detect_outages)
    T, O = tables.build(days, use_lma=use_lma, unreliable=bad)
    out = tables_dir(name)
    T.to_parquet(out / 'minutes.parquet', index=False); O.to_parquet(out / 'objects.parquet', index=False)
    c13, _ = A.load_caches()
    pd.DataFrame({'scan_time': pd.to_datetime(c13['times'], utc=True)}).to_parquet(out / 'abi_scan_times.parquet', index=False)
    print(f'-> {out}', flush=True)
    return T, O


def load_tables(name):
    d = C.HERE / 'data' if name == 'package' else C.TABLES / name
    if not (d / 'objects.parquet').exists():
        raise SystemExit(f'no tables in {d}: run `python pipeline.py build` first')
    return (pd.read_parquet(d / 'minutes.parquet'), pd.read_parquet(d / 'objects.parquet'),
            pd.read_parquet(d / 'abi_scan_times.parquet').scan_time)


def cmd_cv(a):
    from relampago import model as M
    T, O, st = load_tables(a.tables)
    t0 = time.time()
    pred = M.cross_validate(T, O)
    C.PREDS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'time': T.time, 'pred': pred, 'lma': T.lma, 'has_abi': T.abi_age_min.notna()}).to_parquet(
        C.PREDS / 'cv_predictions.parquet', index=False)
    print(f'cross-validated in {time.time() - t0:.0f} s -> {C.PREDS / "cv_predictions.parquet"}')
    print(M.scores(T, pred, st))


def cmd_train(a):
    from relampago import model as M
    T, O, _ = load_tables(a.tables)
    fitted = M.train(T, O)
    fitted['link_km'] = C.LINK_KM
    C.MODELS.mkdir(parents=True, exist_ok=True)
    p = C.MODELS / 'final_model.joblib'
    M.save(fitted, p)
    print(f'trained on {len(T):,} minutes / {len(O):,} object-minutes -> {p}')


def cmd_predict(a):
    from relampago import model as M
    path = Path(a.model) if a.model else C.MODELS / 'final_model.joblib'
    if not path.exists():
        raise SystemExit(f'no model at {path}: run `python pipeline.py train` first')
    fitted = M.load(path)
    if fitted.get('link_km', C.LINK_KM) != C.LINK_KM:
        raise SystemExit(f"the model was trained with storm objects linked at {fitted['link_km']} km but RELAMPAGO_LINK_KM is "
                         f'{C.LINK_KM}: set RELAMPAGO_LINK_KM={fitted["link_km"]:g}')
    use_lma = not a.no_lma
    T, O = cmd_build(a, use_lma=use_lma, name='predict')
    pred, has = M.predict(fitted, T, O)
    C.PREDS.mkdir(parents=True, exist_ok=True)
    out = C.PREDS / f'predictions_{T.time.min():%Y%m%d}_{T.time.max():%Y%m%d}.parquet'
    pd.DataFrame({'time': T.time, 'pred_lma_flashes_per_min': pred, 'glm_flashes_per_min': T.glm,
                  'lma_flashes_per_min': T.lma, 'has_abi': has}).to_parquet(out, index=False)
    print(f'{len(T):,} minutes -> {out}')
    if use_lma and T.lma.notna().all():
        print('note: these days may be in the training data; for out-of-sample scores use `cv`.')
        print(f'predicted / LMA total: {pred.sum() / T.lma.sum():.3f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['download', 'build', 'cv', 'train', 'predict', 'all'])
    ap.add_argument('--days', nargs='*', help='dates, ranges a:b or a CSV with a day column (default: thesis days)')
    ap.add_argument('--no-lma', action='store_true', help='no LMA (download: skip it; predict: GLM + ABI only)')
    ap.add_argument('--detect-outages', action='store_true',
                    help='also drop periods where the LMA is silent > 10 min while GLM is active (for new data)')
    ap.add_argument('--model', help='fitted model file for predict')
    ap.add_argument('--tables', default='train', choices=['train', 'package'],
                    help="cv/train on the tables built by `build` (train) or on the thesis tables shipped in data/ (package)")
    ap.add_argument('--workers', type=int, default=16, help='parallel downloads')
    a = ap.parse_args()
    if a.step == 'all':
        cmd_download(a); cmd_build(a); cmd_cv(a); cmd_train(a)
    else:
        {'download': cmd_download, 'build': cmd_build, 'cv': cmd_cv, 'train': cmd_train, 'predict': cmd_predict}[a.step](a)


if __name__ == '__main__':
    main()

"""Quick GLM activity check for candidate days: every 9th 20-s L2 file (one per 3 min), flashes within 100 km.
Estimated daily count = sampled count x 9. Uses the downloader's file processing (no files kept)."""
import sys, re, time, urllib.request, concurrent.futures as cf
sys.path.insert(0, '/home/ejabad/glm_l2')
import pandas as pd, numpy as np
import download_glm_l2 as D
B = 'https://noaa-goes16.s3.amazonaws.com'
def get(url):
    for k in range(6):
        try: return urllib.request.urlopen(url, timeout=60).read()
        except Exception: time.sleep(2 * (k + 1))
    raise RuntimeError(url)
def keys(h):
    xml = get(f"{B}/?list-type=2&prefix=GLM-L2-LCFA/{h:%Y}/{h.dayofyear:03d}/{h:%H}/").decode()
    return re.findall('<Key>([^<]*)</Key>', xml)[::9]
def n100(k):
    info, fl, _, _ = D.process_file(k)
    if not len(fl): return 0
    return int((D.haversine_km(fl.lat.to_numpy(), fl.lon.to_numpy()) <= 100).sum())
days = sys.argv[1:]
with cf.ThreadPoolExecutor(8) as ex:
    allk = {d: [k for ks in ex.map(keys, [pd.Timestamp(d, tz='UTC') + pd.Timedelta(hours=h) for h in range(24)]) for k in ks] for d in days}
with cf.ProcessPoolExecutor(32) as ex:
    for d in days:
        c = sum(ex.map(n100, allk[d]))
        print(f'{d}: sampled files {len(allk[d])}, GLM flashes <=100 km in sample {c}, estimated day total ~{c * 9}', flush=True)

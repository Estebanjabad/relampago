"""Settings shared by every pipeline step. Values are those of the thesis' final model unless noted.

Paths: everything the pipeline downloads or builds goes under WORK (default ./work next to pipeline.py; set the
environment variable RELAMPAGO_WORK to put it elsewhere, e.g. on a big disk).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get('RELAMPAGO_WORK', HERE / 'work'))
# the three raw folders can each be pointed elsewhere (e.g. at files you already have) with RELAMPAGO_RAW_GLM / _LMA / _ABI
RAW_GLM = Path(os.environ.get('RELAMPAGO_RAW_GLM', WORK / 'raw' / 'glm'))   # parquet per UTC hour (flashes, groups, events, files)
RAW_LMA = Path(os.environ.get('RELAMPAGO_RAW_LMA', WORK / 'raw' / 'lma'))   # RELAMP_LMA_<YYYYMMDD>_level2.tar[.gz] from GHRC
RAW_ABI = Path(os.environ.get('RELAMPAGO_RAW_ABI', WORK / 'raw' / 'abi'))   # .npz per ABI scan: 5-km cell summaries
CLEAN = WORK / 'clean'                  # flashes after the cleaning rules, LMA station lists
TABLES = WORK / 'tables'                # minutes.parquet + objects.parquet: the model's input
MODELS = WORK / 'models'                # fitted models (train)
PREDS = WORK / 'predictions'
CONFIG = HERE / 'config'                # campaign files: thesis day list, LMA unreliable periods

# ---------------------------------------------------------------- geometry
CENTER_LAT, CENTER_LON = -31.7, -64.1   # Cordoba LMA network centre
if os.environ.get('RELAMPAGO_CENTER'):   # e.g. "-21.5,-50.5": run the satellite part elsewhere (tests; no LMA there)
    CENTER_LAT, CENTER_LON = (float(v) for v in os.environ['RELAMPAGO_CENTER'].split(','))
RADIUS_KM = 100.0                       # the estimated quantity: LMA flashes within this circle
GLM_KEEP_KM = 150.0                     # GLM flashes kept when an L2 file is read (saved in RAW_GLM)
GLM_CLEAN_KM = 125.0                    # GLM flashes kept after cleaning
GLM_OBJECT_RADIUS_KM = 115.0            # GLM flashes used to build storm objects (storms crossing the edge are seen whole)
KM_PER_DEG = 6371.0 * np.pi / 180
BASE_CELL_KM, NB = 5.0, 40              # ABI summaries on 40 x 40 cells of 5 km around the centre

# ---------------------------------------------------------------- data selection
LMA_MIN_POINTS = int(os.environ.get('RELAMPAGO_LMA_MIN_POINTS', 5))   # LMA flashes with >= this many located sources
                                        # (5 = GHRC level-2 release threshold, thesis; 10 = Houston LMA release rule)
LMA_CHI2_MAX = float(os.environ['RELAMPAGO_LMA_CHI2_MAX']) if os.environ.get('RELAMPAGO_LMA_CHI2_MAX') else None
# ^ RELAMPAGO archives only: if set, n_points counts only a flash's sources with reduced chi2 <= this and >= 6 stations
#   (1.0 + RELAMPAGO_LMA_MIN_POINTS=10 = the Houston LMA flash rule, for site-to-site comparisons). Default: thesis counts.
LMA_FORMAT = os.environ.get('RELAMPAGO_LMA_FORMAT', 'relampago')      # 'relampago' (GHRC level-2 tars) or 'hlma' (EOL 619.005)
MIN_GLM_FLASHES_PER_DAY = 10            # a UTC day is used when GLM has >= 10 flashes within RADIUS_KM
ABI_CMIP_FROM = '2019-02-01'            # 10.3 um scans from this date on are read from L2 CMIP (as the thesis' ABI file was),
#                                         earlier ones from L1b radiances; both give the same brightness temperature grid
ABI_EXTRA = ['C07', 'C08', 'C11', 'C14', 'C15']   # extra ABI bands, always from L1b radiances
MAX_ABI_AGE_MIN = 20                    # a scan's features are used up to 20 min after its (mid-scan) time
SMALL_FLASH_KM2 = 150.0

# ---------------------------------------------------------------- storm objects
WINDOW_MIN = 10                         # GLM flashes of the last 10 minutes form the objects of a minute
LINK_KM = float(os.environ.get('RELAMPAGO_LINK_KM', 6.0))    # flashes closer than this are linked. Final model: 6 km
#                                         (2026-12-01: log error 0.378 vs 0.389 with the thesis' 12 km; 4 km is worse, 0.395)
ASSIGN_KM = 15.0                        # an LMA flash goes to the object with the nearest GLM flash within 15 km

# ---------------------------------------------------------------- storm groups (cross-validation)
DAY_START_UTC_HOUR = 15                 # convective day 15 UTC -> 15 UTC (local noon)
EVENT_GAP_MIN = 45

# ---------------------------------------------------------------- LMA network
FULL_NETWORK = {'net_nst_1h': 10.0, 'net_nst_day': 10.0}   # used by `predict` when no LMA files are given

# ---------------------------------------------------------------- archives
# GOES-East: GOES-16 until 2025-04-07 15 UTC, GOES-19 after (same position, 75.2 W, and same products)
GOES19_FROM = '2025-04-07 15:00'


FORCE_SATELLITE = os.environ.get('RELAMPAGO_SATELLITE')   # '16' or '19': use that satellite regardless of date
# GOES-19 GLM flashes are corrected to the GOES-16 scale (config/goes19_to_goes16.npz, see relampago/goes19.py);
# RELAMPAGO_G19_CORRECTION=0 turns it off
G19_CORRECTION = os.environ.get('RELAMPAGO_G19_CORRECTION', '1') != '0'
G19_CORRECTION_FILE = Path(os.environ.get('RELAMPAGO_G19_CORRECTION_FILE', HERE / 'config' / 'goes19_to_goes16.npz'))


def satellite(t):
    """GOES-East satellite number at time t."""
    if FORCE_SATELLITE:
        return int(FORCE_SATELLITE)
    t = pd.Timestamp(t)
    return 19 if (t.tz_localize(None) if t.tzinfo else t) >= pd.Timestamp(GOES19_FROM) else 16


def aws(t):
    """NOAA's public bucket of the GOES-East satellite at time t."""
    return f'https://noaa-goes{satellite(t)}.s3.amazonaws.com'


GHRC = 'https://data.ghrc.earthdata.nasa.gov/ghrcw-protected/relampagolma__1'
MIN_NS = 60_000_000_000


def haversine_km(lat, lon, lat0=CENTER_LAT, lon0=CENTER_LON):
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    lat0, lon0 = np.radians(lat0), np.radians(lon0)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def xy_km(lat, lon):
    """Local x/y in km from the centre (equirectangular, as used for objects and ABI cells)."""
    y = (np.asarray(lat) - CENTER_LAT) * KM_PER_DEG
    x = (np.asarray(lon) - CENTER_LON) * KM_PER_DEG * np.cos(np.radians(CENTER_LAT))
    return x, y


def cell_index(lat, lon):
    x, y = xy_km(lat, lon)
    iy = np.clip(((y + RADIUS_KM) // BASE_CELL_KM).astype(int), 0, NB - 1)
    ix = np.clip(((x + RADIUS_KM) // BASE_CELL_KM).astype(int), 0, NB - 1)
    return iy, ix

# ===========================================================================
# config.py — shared settings + helpers, imported by every script.
#
# 3-feature model: distance, swappable batteries (available_80_plus), people waiting (S3 feed).
# ALL master stations are candidates (MEGA-SWAP included); warehouses are removed by the 5x active-batteries rule below.
# One country, one day, one peak window per run.
#
# ---- SETTINGS: edit here, or override with environment variables (COUNTRY, DAY, RUN_NAME) -----------------------
#   COUNTRY   : Rwanda | Kenya | Uganda          (must match the `country` values in master_stations.csv / swaps.csv)
#   DAY       : the calendar day to run, YYYY-MM-DD, in UTC (the day of the pings / swaps / S3 run_date)
#   RUN_NAME  : which route this run belongs to -> outputs go to outputs/<country>_<day>/<RUN_NAME>/
#               use "learned" for Route B (02_learn_weights.py) and "given" for Route A (02_params_from_given_weights.py);
#               06_osrm_road_distance.py compares exactly these two folders.
#   PEAK_LOCAL: peak window in LOCAL hours [start, end)
# TIME ZONES: pings, swaps, S3 run_time = UTC.  available_batteries = LOCAL (interval_start_local).
# ===========================================================================
import os, re, glob
import numpy as np, pandas as pd

def _load_dotenv(path):
    """Load KEY=VALUE lines of final_folder/.env into the environment (real environment variables win). Values are never printed.
    The .env file holds the AWS credentials for 00_fetch_people_waiting.py (see .env.example); it may also set COUNTRY / DAY / RUN_NAME."""
    if not os.path.isfile(path): return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k, v = line.split("=", 1); k = k.replace("export ", "", 1).strip(); v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'": v = v[1:-1]
        if k and k not in os.environ: os.environ[k] = v
_load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

COUNTRY   = os.environ.get("COUNTRY", "Rwanda")
DAY       = pd.Timestamp(os.environ.get("DAY", "2026-09-18"))
RUN_NAME  = os.environ.get("RUN_NAME", "learned")
PEAK_LOCAL = (16, 20)                                           # [16:00, 20:00) local
UTC_OFFSET_BY_COUNTRY = {"rwanda": 2, "kenya": 3, "uganda": 3}  # no DST in any of them
# -----------------------------------------------------------------------------------------------------------------

# =================================================================================================================
# >>> EDIT HERE (1 of 2): WAREHOUSE / STORAGE FILTER — uses the ACTIVE-BATTERIES file (input_files/active_batteries.csv)
#
# Rule: a station is a WAREHOUSE (not a swap point) and is dropped from a rider's candidates when, at the event time,
#       its swappable batteries (available_80_plus)  >=  STORAGE_MULT x its active batteries.
#       MEGA-SWAP stations are NOT special-cased: they stay unless they trip the same rule.
#
# The file comes from query_files/query_to_extract_active_&_charged_batteries.txt. Column names are DETECTED, not fixed:
#   - the station column  = the first name in ACTIVE_STATION_COLS that exists in the file (holds station CODES, or station NAMES)
#   - the value column    = the first name in ACTIVE_VALUE_COLS   that exists in the file
# If your file uses other column names, ADD THEM TO THESE TWO LISTS (order = priority). Nothing else needs editing.
# Spaces / underscores / upper-lower case in column names are ignored when matching.
# If a station appears in several rows, its LARGEST value is used.  Stations missing from the file, or with a value <= 0,
# are KEPT (the rule cannot be applied) and are flagged in the printout.
# =================================================================================================================
USE_STORAGE_FILTER   = True        # False = run without the filter (not recommended)
STORAGE_MULT         = 5           # drop when swappable >= STORAGE_MULT x active batteries
ACTIVE_STATION_COLS  = ["station_code", "station_id", "swap_station_id", "attached_to_details", "station_name", "station"]
ACTIVE_VALUE_COLS    = ["active_batteries", "max_working_batteries", "max_batteries", "charged_batteries", "active_and_charged_batteries"]
# =================================================================================================================

COUNTRY_CODE_PREFIX = {"rwanda": "RW", "kenya": "KE", "uganda": "UG"}   # station codes look like RW-SS-0000931

if COUNTRY.lower() not in UTC_OFFSET_BY_COUNTRY:
    raise SystemExit(f"config: unknown COUNTRY '{COUNTRY}'. Use one of {[c.title() for c in UTC_OFFSET_BY_COUNTRY]}.")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                    # .../final_folder
RUN_ID    = f"{COUNTRY.lower()}_{DAY:%Y%m%d}"                   # keeps different countries / days apart
OUT_BASE  = os.path.join(ROOT, "outputs", RUN_ID)
OUT       = os.path.join(OUT_BASE, RUN_NAME)
INTER     = os.path.join(ROOT, "intermediate", RUN_ID)          # shared by both routes (events / candidates / travel distance)
os.makedirs(OUT, exist_ok=True); os.makedirs(INTER, exist_ok=True)

INPUT_DIR = os.path.join(ROOT, "input_files")                   # ALL inputs live here (see README)
PINGS  = os.path.join(INPUT_DIR, "pings.csv")
SWAPS  = os.path.join(INPUT_DIR, "swaps.csv")
AVAIL  = os.path.join(INPUT_DIR, "available_batteries.csv")
MASTER = os.path.join(INPUT_DIR, "master_stations.csv")
ACTIVE = next((p for p in (os.path.join(INPUT_DIR, "active_batteries.csv"), os.path.join(INPUT_DIR, "active_batteries.xlsx")) if os.path.isfile(p)),
              os.path.join(INPUT_DIR, "active_batteries.csv"))
WAIT_DIR = os.path.join(INPUT_DIR, "people_waiting_at_ss", f"run_date={DAY:%Y%m%d}")

UTC_OFFSET_H = UTC_OFFSET_BY_COUNTRY[COUNTRY.lower()]
PEAK_START_UTC = DAY + pd.Timedelta(hours=PEAK_LOCAL[0] - UTC_OFFSET_H)   # e.g. Rwanda 16:00 local = 14:00 UTC
PEAK_END_UTC   = DAY + pd.Timedelta(hours=PEAK_LOCAL[1] - UTC_OFFSET_H)   # e.g. Rwanda 20:00 local = 18:00 UTC

def check_inputs():
    """Stop early, with a clear message, if an input is missing."""
    miss = [p for p in (PINGS, SWAPS, AVAIL, MASTER) + ((ACTIVE,) if USE_STORAGE_FILTER else ()) if not os.path.isfile(p)]
    if not glob.glob(os.path.join(WAIT_DIR, "run_time=*", "*.parquet")): miss.append(WAIT_DIR + "/run_time=*/*.parquet")
    if miss: raise SystemExit("Missing input file(s) - see README 'Input files':\n  " + "\n  ".join(miss))

SOC_EVENT = 20.0                  # event = first ping <= 20% SOC
RANGE_SLOPE, RANGE_INTERCEPT = 0.9997, -1.582
SF_LOW, SF_HIGH, RADIUS_FLOOR_KM = 0.50, 0.70, 0.5
MAX_DEST = 90
SWAP_AFTER_MAX_H = 3              # actual swap = first swap of that battery within 3h after the event
MIN_PER_KM, MIN_PER_PERSON, BUFFER_BONUS, SWAP1_PENALTY = 3.0, 3.0, 0.5, 5.0
MIN_SWAP_SHOW = 1

norm = lambda s: str(s).strip().lower()
_MEGA = re.compile(r"\bmega\b", re.I)
def is_mega(name): return bool(_MEGA.search(str(name)))

def MAX_RANGE(soc): return max(0.0, RANGE_SLOPE * float(soc) + RANGE_INTERCEPT)
def reachable_km(soc):
    rng = MAX_RANGE(soc); sf = SF_LOW + (SF_HIGH - SF_LOW) * min(soc, 20.0) / 20.0
    return min(max(sf * rng, RADIUS_FLOOR_KM), rng)
def cost_3feature(dist, wait, swap):
    spare = max(swap - wait - 1, 0); pen = SWAP1_PENALTY if swap == 1 else 0.0
    return dist * MIN_PER_KM + wait * MIN_PER_PERSON - spare * BUFFER_BONUS + pen

def haversine_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, [la1, lo1, la2, lo2])
    a = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def load_master():
    m = pd.read_csv(MASTER); m = m[m.country.astype(str).str.strip().str.lower() == COUNTRY.lower()].copy()
    if m.empty: raise SystemExit(f"config: master_stations.csv has no stations for country '{COUNTRY}'.")
    # a rider is only ever offered stations of his own country: country column AND station-code prefix (RW-/KE-/UG-) must agree
    pre = COUNTRY_CODE_PREFIX[COUNTRY.lower()] + "-"; ok = m.station_code.astype(str).str.upper().str.startswith(pre)
    if (~ok).any(): print(f"config: WARNING dropped {int((~ok).sum())} master row(s) of country {COUNTRY} whose station_code does not start with '{pre}': "
                          f"{m.loc[~ok, 'station_code'].astype(str).tolist()[:5]}")
    m = m[ok].copy()
    m["is_mega"] = m.station.map(is_mega)             # informational only - MEGA stations are NOT excluded
    return m.drop_duplicates("station_code").reset_index(drop=True)

def load_wait_pivot():
    """S3 snapshots -> DataFrame index=snapshot UTC time, cols=station code, values=people waiting (absent=0)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(WAIT_DIR, "run_time=*", "*.parquet"))):
        hhmm = os.path.basename(os.path.dirname(f)).split("=")[1]
        d = pd.read_parquet(f)[["swap_station_id", "people_waiting"]]
        d["t"] = DAY + pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[2:]))
        rows.append(d)
    w = pd.concat(rows)
    return w.pivot_table(index="t", columns="swap_station_id", values="people_waiting", aggfunc="max").fillna(0).sort_index()

def load_avail_pivot():
    """available_80_plus per station per 15-min interval, index converted LOCAL -> UTC."""
    a = pd.read_csv(AVAIL); a = a[a.level == "station"]
    a["t"] = pd.to_datetime(a.interval_start_local) - pd.Timedelta(hours=UTC_OFFSET_H)
    return a.pivot_table(index="t", columns="station_id", values="available_batteries_80_plus", aggfunc="max").fillna(0).sort_index()

def lookup(piv, T, code):
    """value at the latest snapshot <= T for station code (0 if absent)."""
    i = piv.index.searchsorted(T, side="right") - 1
    if i < 0 or code not in piv.columns: return 0
    return int(piv.iloc[i][code])


# ---------------------------------------------------------------------------------------------------------------
# WAREHOUSE FILTER helpers  (settings to edit are in the ">>> EDIT HERE (1 of 2)" block near the top of this file)
# ---------------------------------------------------------------------------------------------------------------
def _ckey(c): return re.sub(r"[\s_]+", "_", str(c).strip().lower())

def load_active_batteries(master):
    """-> dict station_code -> active batteries (largest value per station).  {} if the filter is switched off."""
    if not USE_STORAGE_FILTER: return {}
    df = pd.read_excel(ACTIVE) if ACTIVE.lower().endswith(".xlsx") else pd.read_csv(ACTIVE)
    cols = {_ckey(c): c for c in df.columns}
    scol = next((cols[_ckey(c)] for c in ACTIVE_STATION_COLS if _ckey(c) in cols), None)
    vcol = next((cols[_ckey(c)] for c in ACTIVE_VALUE_COLS if _ckey(c) in cols), None)
    if scol is None or vcol is None:
        raise SystemExit(f"config: cannot read {os.path.basename(ACTIVE)}.\n  columns found     : {list(df.columns)}\n"
                         f"  station column wanted: one of {ACTIVE_STATION_COLS}  -> {'FOUND ' + scol if scol else 'NOT FOUND'}\n"
                         f"  value column wanted  : one of {ACTIVE_VALUE_COLS}  -> {'FOUND ' + vcol if vcol else 'NOT FOUND'}\n"
                         f"  FIX: add your column names to ACTIVE_STATION_COLS / ACTIVE_VALUE_COLS in config.py (block '>>> EDIT HERE (1 of 2)').")
    up2code = {c.upper(): c for c in master.station_code}; n2c = {norm(n): c for n, c in zip(master.station, master.station_code)}
    key = df[scol].astype(str).str.strip()
    code = key.map(lambda x: up2code.get(x.upper()) or n2c.get(norm(x)))
    d = pd.DataFrame({"code": code, "v": pd.to_numeric(df[vcol], errors="coerce")}).dropna(); d = d[d.v > 0]
    act = d.groupby("code").v.max().to_dict()
    print(f"config: active-batteries file {os.path.basename(ACTIVE)} | station column '{scol}' | value column '{vcol}' | "
          f"{len(act)} of {len(up2code)} {COUNTRY} stations have a usable value ({len(up2code) - len(act)} kept unfiltered, rule not applicable)")
    return act

def is_storage(swappable, active):
    """True = warehouse: swappable batteries >= STORAGE_MULT x active batteries (active unknown or <= 0 -> False)."""
    return (active > 0) & (swappable >= STORAGE_MULT * active)

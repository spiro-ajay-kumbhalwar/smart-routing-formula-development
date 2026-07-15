# ===========================================================================
# config.py  —  central configuration for the 3-feature smart-routing model.
#
# ONE place for every path, constant, and shared helper so each stage stays
# small and there is a single source of truth. All timestamps in every input
# are UTC (Uganda = UTC+3, no DST); 6-8pm local = UTC 15:00-17:00.
# ===========================================================================
import os
import numpy as np
import pandas as pd

# ---- folders (self-contained; everything lives under the model root) -------
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
ROOT    = os.path.dirname(SCRIPTS)
INPUTS  = os.path.join(ROOT, "inputs")
INTER   = os.path.join(ROOT, "intermediate")
OUTPUTS = os.path.join(ROOT, "outputs")
DOCS    = os.path.join(ROOT, "docs")
for d in (INTER, OUTPUTS, DOCS):
    os.makedirs(d, exist_ok=True)

# ---- inputs ----------------------------------------------------------------
# NOT in the repo (862 MB, over GitHub's 100 MB limit). Only stage 03 reads it;
# drop the file in here if you need to rebuild waits from raw pings. Stages
# 04-05 run without it, off intermediate/candidates_with_wait_p95_90.csv.
TELEMETRY   = os.path.join(INPUTS, "telemetry_full_day_UG.csv")     # full-day battery pings (UTC) , IoT data (2 mins freq)
SWAP_FILE   = os.path.join(INPUTS, "swap_data.csv")                 # all-country swaps (Uganda filtered)
MASTER_FILE = os.path.join(INPUTS, "master_station_table.csv")     # station name/code/lat/lon
# station capacity + utilisation — used ONLY for the storage filter (is_storage).
# NOT a scoring feature.
CAPACITY_FILE = os.path.join(INPUTS, "station_capacity_utilisation.xlsx")

# ---- cached OSRM geometry (reused; treatment-independent) -------------------
# candidate set + road distances + swappable snapshot per event. The `wait`
# column inside its station cells is recomputed fresh by stage 03.
CANDIDATES_CACHED = os.path.join(INTER, "candidates_geometry_cached.csv")
TRAVEL_CACHED     = os.path.join(INTER, "travel_distance_cached.csv")

# ---- generated intermediates ----------------------------------------------
WIDE_WAIT  = os.path.join(INTER, "candidates_with_wait_p95_90.csv")  # stage 03 out

# ---- final outputs ---------------------------------------------------------
ENRICHED   = os.path.join(OUTPUTS, "enriched.csv")                   # stage 04
SCORES_TOP10 = os.path.join(OUTPUTS, "station_scores_top10.csv")     # stage 05

# ===========================================================================
# DECISION CONSTANTS  (each documented in docs/DECISIONS.md)
# ===========================================================================
DEPLETED_SOC = 49.0    # "p95 SOC": 95% of real swaps happen at <=49% -> a battery
                       # at/below 49% is a rider who genuinely came to swap.
LOOKBACK_MIN = 90      # a rider still counts as "waiting" if they arrived in the
                       # last 90 min (covers the bulk of real dwell times).

# waiting-detection geometry (how we decide a battery is genuinely queued)
RADIUS_M       = 100.0  # battery is "at" the station within 100 m
FAR_M          = 300.0  # must have arrived from >300 m away (a real arrival)
PRESENT_TOL_MIN= 3      # still present if pinged within the last 3 min
CHARGE_RISE    = 3.0    # SOC risen >3 above arrival => charging on the rack, not waiting

# reachable-range model (SUPPLIED by engineering; validated in stage 00)
RANGE_SLOPE, RANGE_INTERCEPT = 0.9997, -1.582   # max_range_km(SoC) = 0.9997*SoC - 1.582
SF_LOW, SF_HIGH, RADIUS_FLOOR_KM = 0.50, 0.70, 0.5   # safety factor 0.5 (0%) -> 0.7 (>=20%)

# 3-feature cost function weights (hand-set, interpretable minutes)
MIN_PER_KM     = 3.0   # ~20 km/h -> 3 min per km of travel
MIN_PER_PERSON = 3.0   # ~3 min to serve each person ahead in the queue
BUFFER_BONUS   = 0.5   # small bonus per spare battery (tie-break)
SWAP1_PENALTY  = 5.0   # +5 min if only 1 battery left (last-battery risk)

# reporting
SWAP_WINDOW_LOCAL = "6-8pm"           # the hotspot window (local time)
SWAP_WINDOW_UTC_HOURS = [15, 16]      # 6-8pm local = UTC 15:00-17:00
ADOPTION = 0.80                        # benefit sim: 80% follow the recommendation

EARTH_R_M = 6_371_000.0
NS = 60 * 1_000_000_000                # nanoseconds per minute

# ---- shared range / radius helpers -----------------------------------------
def MAX_RANGE(soc):
    return max(0.0, RANGE_SLOPE * float(soc) + RANGE_INTERCEPT)
def safety_factor(soc):
    return SF_LOW + (SF_HIGH - SF_LOW) * min(soc, 20.0) / 20.0
def reachable_km(soc):
    rng = MAX_RANGE(soc)
    return min(max(safety_factor(soc) * rng, RADIUS_FLOOR_KM), rng)

# ---- shared candidate / cost helpers ---------------------------------------
def haversine_m(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, [a1, o1, a2, o2])
    d = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return EARTH_R_M * 2 * np.arcsin(np.sqrt(d))

def cost_3feature(dist, wait, swap):
    """Minute-equivalent hassle score, lower = better (no utilisation term)."""
    spare = max(swap - wait - 1, 0)
    pen = SWAP1_PENALTY if swap == 1 else 0.0
    return dist * MIN_PER_KM + wait * MIN_PER_PERSON - spare * BUFFER_BONUS + pen

# ---- storage-station filter ------------------------------------------------
# A candidate whose swappable count at T is >= 5x the station's "max working
# batteries" is acting as a battery STORE (warehouse), not a swap point, so it
# is dropped from consideration. Uses station capacity only (not a scoring
# feature). Without this, high-stock warehouses dominate every recommendation.
STORE_MULT = 5.0
_MAXMAP = None
def _build_maxmap():
    d = pd.read_excel(CAPACITY_FILE); d = d[d.country == "Uganda"].copy()
    d["mwb"] = pd.to_numeric(d["max working batteries"], errors="coerce")
    code2max = d.groupby(d.station_code.astype(str).str.strip())["mwb"].median().to_dict()
    m = pd.read_csv(MASTER_FILE); name2max = {}
    for name, code in zip(m.station, m.station_code):
        mx = code2max.get(str(code).strip())
        if mx is not None and mx == mx:
            name2max[str(name).strip().lower()] = float(mx)
    for nm, mx in zip(d.attached_to_details, d["mwb"]):
        if pd.notna(nm) and pd.notna(mx):
            name2max.setdefault(str(nm).strip().lower(), float(mx))
    return name2max

def is_storage(name, swap):
    global _MAXMAP
    if _MAXMAP is None: _MAXMAP = _build_maxmap()
    mx = _MAXMAP.get(str(name).strip().lower())
    return mx is not None and swap >= STORE_MULT * mx   # unknown capacity -> never dropped

def warehouse_set(enriched_df, thresh=0.5):
    """Stations to exclude from reporting as warehouses. Two ways in:
    (a) quantitative — flagged `storage` (swap >= 5x max working batteries) in
        > `thresh` of their candidate appearances; (b) name-based — the station
        name literally contains 'warehouse' (catches up-country stores whose
        stock never crosses the 5x threshold). Reporting-only; routing uses
        is_storage per-moment."""
    import ast
    from collections import defaultdict
    stcols = [c for c in enriched_df.columns if c.startswith("station_") and c.split("_")[1].isdigit()]
    appear, storage, names = defaultdict(int), defaultdict(int), set()
    for _, r in enriched_df.iterrows():
        for c in stcols:
            cell = r[c]
            if not isinstance(cell, str) or cell.strip() in ("{}", ""): continue
            try: (n, v), = ast.literal_eval(cell).items()
            except (ValueError, SyntaxError): continue
            n = n.strip(); appear[n] += 1; names.add(n)
            if v.get("storage", 0) == 1: storage[n] += 1
    quant = {s for s in appear if storage[s] / appear[s] > thresh}
    named = {s for s in names if "warehouse" in s.lower()}
    return quant | named

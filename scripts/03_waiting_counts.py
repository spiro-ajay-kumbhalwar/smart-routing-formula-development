# ===========================================================================
# 03_waiting_counts.py  —  compute the "people waiting" value for every
# candidate station at each event's moment T.  Logic ported verbatim from the
# verified recompute_wait_p95_90.py; constants come from config.
#
# A battery counts as WAITING at station s at time T only if it:
#   - is depleted (SOC <= 49, p95 cutoff)  -> a rider who came to swap
#   - arrived within the last 90 min        -> still in the queue
#   - arrived from >300 m away (confirmed)   -> a real arrival, not a parked bike
#   - is still present (pinged in last 3 min)
#   - is NOT charging (SOC not risen >3 above arrival) -> excludes rack batteries
#   - has NOT already swapped (checked vs the swap log)
#   - is not the event's own battery
#
# Reuses the cached candidate geometry (station set + road km + swap counts);
# ONLY the `wait` inside each station cell is (re)computed here.
#
# In : intermediate/candidates_geometry_cached.csv
# Out: intermediate/candidates_with_wait_p95_90.csv
# For master station table run this query in Athena
# 	SELECT 
# -- 	station_name AS station,
# -- 		CAST(latitude AS DOUBLE) AS station_lat,
# -- 		CAST(longitude AS DOUBLE) AS station_lon,
# -- 		station_code,
# -- 		country
#         -- COUNT(*)
# 	FROM awsdatacatalog.prod_curated_db.station_master WHERE "status" = 'Active' AND "country" = 'Uganda' 
# 
# For swap data, run this query
# SELECT * FROM awsdatacatalog.prod_curated_db.all_swapping_history LIMIT 10
# ===========================================================================
import ast
import numpy as np, pandas as pd
from sklearn.neighbors import BallTree
import config as C

# --- master stations + BallTree ---------------------------------------------
m = pd.read_csv(C.MASTER_FILE)
m = m[m.station_lat.between(-2, 5) & m.station_lon.between(29, 35)].drop_duplicates("station").reset_index(drop=True)
st_lat = m.station_lat.values; st_lon = m.station_lon.values; st_name = m.station.values
name_to_idx = {str(n).strip(): i for i, n in enumerate(st_name)}
tree = BallTree(np.radians(m[["station_lat", "station_lon"]].values), metric="haversine")

# --- swap log (to exclude batteries that already swapped) --------------------
sw = pd.read_csv(C.SWAP_FILE); sw = sw[sw["Country"] == "Uganda"].copy()
sw["t"] = pd.to_datetime(sw["Swap Date"], errors="coerce"); sw = sw.dropna(subset=["t"])
sw["bms"] = sw["Incoming Battery OEM"].astype(str).str.strip()
swap_by_bms = {k: np.sort(v.values.astype("datetime64[ns]").astype(np.int64))
               for k, v in sw.groupby("bms")["t"]}

# --- telemetry -> per-battery visit store -----------------------------------
b = pd.read_csv(C.TELEMETRY, usecols=["_time", "bms_id", "battery_soc",
        "location_latitude", "location_longitude", "country"])
b["_time"] = pd.to_datetime(b["_time"], errors="coerce")
b["battery_soc"] = pd.to_numeric(b["battery_soc"], errors="coerce")
b = b[b.country == "Uganda"].dropna(subset=["_time", "battery_soc", "location_latitude", "location_longitude"])
b = b[b.location_latitude.between(-2, 5) & b.location_longitude.between(29, 35)]
cand = set(b.groupby("bms_id").battery_soc.min().pipe(lambda s: s[s <= C.DEPLETED_SOC].index))
b = b[b.bms_id.isin(cand)].sort_values(["bms_id", "_time"]).reset_index(drop=True)
q = tree.query(np.radians(b[["location_latitude", "location_longitude"]].values), k=1)
sidx = q[1][:, 0]; dist = q[0][:, 0] * C.EARTH_R_M
t_ns = b["_time"].values.astype("datetime64[ns]").astype(np.int64); soc = b["battery_soc"].values
lat = b["location_latitude"].values; lon = b["location_longitude"].values; bms = b["bms_id"].values

store = {}; starts = np.r_[0, np.where(bms[1:] != bms[:-1])[0] + 1, len(bms)]
for g in range(len(starts) - 1):
    i0, i1 = starts[g], starts[g + 1]; state = None; cur = None
    for i in range(i0, i1):
        if state is None:
            if dist[i] <= C.RADIUS_M:
                s = sidx[i]; prevd = C.haversine_m(lat[i-1], lon[i-1], st_lat[s], st_lon[s]) if i > i0 else np.nan
                cur = {"bms": bms[i], "arr_ns": int(t_ns[i]), "arr_soc": float(soc[i]),
                       "confirmed": (i > i0 and prevd > C.FAR_M), "in_t": [t_ns[i]], "in_soc": [soc[i]]}; state = s
        else:
            s = state
            if sidx[i] == s and dist[i] <= C.RADIUS_M:
                cur["in_t"].append(t_ns[i]); cur["in_soc"].append(soc[i])
            elif dist[i] > C.FAR_M or (sidx[i] != s and dist[i] <= C.RADIUS_M):
                cur["in_t"] = np.array(cur["in_t"]); cur["in_soc"] = np.array(cur["in_soc"])
                store.setdefault(s, []).append(cur); state = None; cur = None
                if dist[i] <= C.RADIUS_M:
                    s2 = sidx[i]; prevd = C.haversine_m(lat[i-1], lon[i-1], st_lat[s2], st_lon[s2])
                    cur = {"bms": bms[i], "arr_ns": int(t_ns[i]), "arr_soc": float(soc[i]),
                           "confirmed": (prevd > C.FAR_M), "in_t": [t_ns[i]], "in_soc": [soc[i]]}; state = s2
    if cur is not None:
        cur["in_t"] = np.array(cur["in_t"]); cur["in_soc"] = np.array(cur["in_soc"]); store.setdefault(state, []).append(cur)
print(f"visit store built for {len(store)} stations")

def count_waiting(s, T, exclude):
    vs = store.get(s)
    if not vs: return 0
    waiting = set()
    for v in vs:
        if not v["confirmed"] or v["arr_ns"] > T or T - v["arr_ns"] > C.LOOKBACK_MIN * C.NS: continue
        tt = v["in_t"]; k = np.searchsorted(tt, T, "right")
        if k == 0 or tt[k-1] < T - C.PRESENT_TOL_MIN * C.NS: continue
        s_at = v["in_soc"][k-1]
        if s_at > C.DEPLETED_SOC or s_at > v["arr_soc"] + C.CHARGE_RISE: continue
        st = swap_by_bms.get(v["bms"])
        if st is not None and np.any((st >= v["arr_ns"]) & (st <= T)): continue
        if v["bms"] != exclude: waiting.add(v["bms"])
    return len(waiting)

# --- rewrite the wide file: replace only the `wait` inside each station cell --
af = pd.read_csv(C.CANDIDATES_CACHED, parse_dates=["time_at_low_point"])
stat_cols = [c for c in af.columns if c.startswith("station_") and c.split("_")[1].isdigit()]
miss = set(); n_old = n_new = 0
new_cells = {c: [] for c in stat_cols}
for _, r in af.iterrows():
    T_int = np.datetime64(r.time_at_low_point, "ns").astype(np.int64)
    for c in stat_cols:
        cell = r[c]
        if not isinstance(cell, str) or cell.strip() in ("{}", ""):
            new_cells[c].append({}); continue
        (name, v), = ast.literal_eval(cell).items()
        s = name_to_idx.get(str(name).strip())
        w = count_waiting(s, T_int, r.bms_id) if s is not None else int(v.get("wait", 0))
        if s is None: miss.add(name)
        n_old += int(v.get("wait", 0)); n_new += int(w)
        new_cells[c].append({name: {"swap": int(v["swap"]), "wait": int(w)}})
for c in stat_cols: af[c] = new_cells[c]
af.to_csv(C.WIDE_WAIT, index=False)
print(f"Saved -> {C.WIDE_WAIT}  ({len(af)} events)")
print(f"total wait mass  cached={n_old}  p95_90={n_new}  (delta {n_new-n_old:+d})")
if miss: print(f"names not in master (kept cached wait): {len(miss)}")

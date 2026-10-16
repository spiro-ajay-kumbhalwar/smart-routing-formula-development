# STAGE 02b — how far each rider actually rode between the low-SOC event and the swap (same method as the
# earlier pipelines' 02_travel_distance.py): sum of haversine hops between consecutive pings from T to the swap time.
# end_reason: "swap"  = pings cover the swap time (distance complete)
#             "pings_end_before_swap" = swap happened after the last ping (pings stop 20:00 UTC) -> distance is PARTIAL
import time, numpy as np, pandas as pd
import config as C
MAX_KMH = 120.0
t0 = time.time()
ev = pd.read_csv(f"{C.INTER}/events.csv", parse_dates=["T_utc", "actual_swap_t_utc"])
ev = ev[ev.actual_swap_t_utc.notna()]
p = pd.read_csv(C.PINGS, usecols=["datetime_utc", "bms_id", "battery_soc", "location_latitude", "location_longitude"])
p = p[p.bms_id.isin(set(ev.bms_id))].dropna(); p["t"] = pd.to_datetime(p.datetime_utc)
p = p[(p.location_latitude != 0) & (p.location_longitude != 0)].drop_duplicates(["bms_id", "t"]).sort_values(["bms_id", "t"])
G = {k: v for k, v in p.groupby("bms_id")}
rows = []
for r in ev.itertuples():
    g = G.get(r.bms_id)
    if g is None: continue
    g = g[g.t >= r.T_utc]
    if len(g) < 2: continue
    t = g.t.values; la, lo = g.location_latitude.values, g.location_longitude.values
    sw = np.datetime64(r.actual_swap_t_utc)
    idx = np.searchsorted(t, sw, "right") - 1
    if idx < 1: continue
    reason = "swap" if sw <= t[-1] + np.timedelta64(10, "m") else "pings_end_before_swap"
    seg = C.haversine_km(la[:idx], lo[:idx], la[1:idx+1], lo[1:idx+1])
    hrs = np.maximum(np.diff(t[:idx+1]).astype("timedelta64[s]").astype(float) / 3600.0, 1e-6)
    bad = (seg / hrs) > MAX_KMH                       # GPS glitch: implied speed > 120 km/h -> hop dropped
    raw = float(np.nansum(seg)); seg = np.where(bad, 0.0, seg)
    rows.append({"bms_id": r.bms_id, "end_reason": reason, "duration_min": round(float((t[idx] - t[0]) / np.timedelta64(1, "m")), 1),
                 "path_distance_km": round(float(np.nansum(seg)), 3), "path_distance_raw_km": round(raw, 3), "n_glitch_hops": int(bad.sum()),
                 "straight_distance_km": round(float(C.haversine_km(la[0], lo[0], la[idx], lo[idx])), 3), "n_pings": int(idx + 1)})
out = pd.DataFrame(rows); out.to_csv(f"{C.INTER}/travel_distance_per_battery.csv", index=False)
print(f"-> travel_distance_per_battery.csv  {len(out):,} of {len(ev):,} swapped events  [{time.time()-t0:.0f}s]")
print(out.end_reason.value_counts().to_dict()); print("events with >=1 glitch hop dropped:", int((out.n_glitch_hops > 0).sum()), "| raw max", out.path_distance_raw_km.max()); print(out.groupby("end_reason").path_distance_km.describe().round(2).to_string())

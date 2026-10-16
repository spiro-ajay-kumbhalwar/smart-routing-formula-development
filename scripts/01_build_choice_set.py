# STAGE 01 — events + candidate base stations with the 3 features at event time T.
#   EVENT     : swap-log battery's first ping <= 20% SOC, T in [14:00,18:00) UTC (16-20 local)
#   ACTUAL    : that battery's first swap within 3h after T (station name -> code)
#   CANDIDATE : ALL master stations of the country (MEGA-SWAP included) within max range (haversine km),
#               minus WAREHOUSES: swappable >= 5 x active batteries at event time (see config.py '>>> EDIT HERE (1 of 2)')
#   swap_batt : available_80_plus, latest 15-min interval start <= T   (file is local -> shifted to UTC)
#   people_wait: S3 people_waiting, latest snapshot <= T               (run_time is UTC)
import time, numpy as np, pandas as pd
import config as C
C.check_inputs()
t0 = time.time()
print(f"run: {C.COUNTRY} | day {C.DAY:%Y-%m-%d} UTC | peak {C.PEAK_LOCAL[0]}:00-{C.PEAK_LOCAL[1]}:00 local = {C.PEAK_START_UTC:%H:%M}-{C.PEAK_END_UTC:%H:%M} UTC")
m = C.load_master(); base = m.reset_index(drop=True)            # ALL stations of the country; MEGA-SWAP are NOT excluded
print(f"master {len(m)} stations (incl. {int(m.is_mega.sum())} MEGA-SWAP) = candidate universe")
bcode = base.station_code.values; blat, blon = base.station_lat.values, base.station_lon.values
ACT = C.load_active_batteries(m)                                  # {station_code: active batteries}; {} when the filter is off
act_arr = np.array([ACT.get(c, np.nan) for c in bcode], dtype=float)   # aligned with bcode; NaN = unknown -> never filtered

sw = pd.read_csv(C.SWAPS); sw = sw[sw.Country.astype(str).str.strip().str.lower() == C.COUNTRY.lower()].copy()
# Battery IDs are matched CASE-INSENSITIVELY: the swap log and the pings spell the same battery with different
# capitalisation (e.g. swap "A7246Ax1A1RF003728" vs ping "A7246AX1A1RF003728"). bms_key = lower-cased helper key used
# only for matching; the original bms_id (pings spelling) is what every output column keeps. See README.
sw["t"] = pd.to_datetime(sw["Swap Date"]); sw["bms_key"] = sw["Incoming Battery OEM"].astype(str).str.strip().str.lower()
ids = set(sw.bms_key[sw.bms_key.str.match(r"^[a-z0-9]{6,}$")])

p = pd.read_csv(C.PINGS, usecols=["datetime_utc", "bms_id", "battery_soc", "location_latitude", "location_longitude"])
p["bms_key"] = p.bms_id.astype(str).str.strip().str.lower()
p = p[p.bms_key.isin(ids)].dropna(); p["t"] = pd.to_datetime(p.datetime_utc)
p = p[(p.location_latitude != 0) & (p.location_longitude != 0)]
low = p[p.battery_soc <= C.SOC_EVENT].sort_values("t")
ev = low.groupby("bms_key", as_index=False).first()          # first low ping per battery; bms_id keeps the pings spelling
n_all = len(ev)
ev = ev[(ev.t >= C.PEAK_START_UTC) & (ev.t < C.PEAK_END_UTC)].sort_values(["t", "bms_id"]).reset_index(drop=True)
print(f"events: {len(ev):,} in peak (of {n_all:,} low-SOC batteries in the ping window)  [{time.time()-t0:.0f}s]")

# station name -> code (master + available file names)
a = pd.read_csv(C.AVAIL); a = a[a.level == "station"]
name2code = {C.norm(n): c for n, c in zip(a.station_name, a.station_id)}
name2code.update({C.norm(n): c for n, c in zip(m.station, m.station_code)})
sw_sorted = sw.sort_values("t"); sw_by = {k: v for k, v in sw_sorted.groupby("bms_key")}

W, A = C.load_wait_pivot(), C.load_avail_pivot()
def series_at(piv, T):
    i = piv.index.searchsorted(T, side="right") - 1
    return (piv.iloc[i] if i >= 0 else pd.Series(dtype=float)), (piv.index[i] if i >= 0 else pd.NaT)
wcols, acols = set(W.columns), set(A.columns)

ev_rows, cand_rows = [], []
for r in ev.itertuples():
    T, soc = r.t, float(r.battery_soc); rng = C.MAX_RANGE(soc); safe = C.reachable_km(soc)
    s = sw_by.get(r.bms_key)
    act_name = act_code = None; act_t = pd.NaT
    if s is not None:
        s2 = s[(s.t >= T) & (s.t <= T + pd.Timedelta(hours=C.SWAP_AFTER_MAX_H))]
        if len(s2):
            act_name = str(s2.iloc[0]["Station"]).strip(); act_t = s2.iloc[0].t
            act_code = name2code.get(C.norm(act_name))
    wS, wT = series_at(W, T); aS, aT = series_at(A, T)
    d = C.haversine_km(r.location_latitude, r.location_longitude, blat, blon)
    sel = np.where(d <= rng)[0]
    # ---------------------------------------------------------------------------------------------------------
    # >>> EDIT HERE (2 of 2): WHERE THE WAREHOUSE RULE IS APPLIED (per event, using swappable batteries at event time T).
    #     To change the rule itself (multiplier, which column) edit config.py block '>>> EDIT HERE (1 of 2)';
    #     to change HOW it is applied (e.g. compare against the day's maximum instead of the value at T) edit the
    #     two lines below.  Dropped stations are recorded in events.csv (n_storage_dropped / storage_dropped_stations).
    swap_at_T = aS.reindex(bcode).fillna(0).values.astype(float)
    storage = C.is_storage(swap_at_T, np.nan_to_num(act_arr, nan=0.0)) if ACT else np.zeros(len(bcode), bool)
    # ---------------------------------------------------------------------------------------------------------
    dropped = sel[storage[sel]]; sel = sel[~storage[sel]]
    sel = sel[np.argsort(d[sel])][:C.MAX_DEST]                    # nearest MAX_DEST stations that are NOT warehouses
    for j in sel:
        cand_rows.append((r.bms_id, bcode[j], base.station[j], round(float(d[j]), 3),
                          int(aS.get(bcode[j], 0)), int(wS.get(bcode[j], 0))))
    act_d = (float(C.haversine_km(r.location_latitude, r.location_longitude,
             *(m.loc[m.station_code == act_code, ["station_lat", "station_lon"]].iloc[0].values)))
             if act_code in set(m.station_code) else np.nan)
    ev_rows.append(dict(bms_id=r.bms_id, soc=soc, T_utc=T, T_local=T + pd.Timedelta(hours=C.UTC_OFFSET_H),
        lat=r.location_latitude, lon=r.location_longitude, max_range_km=round(rng, 3), safe_radius_km=round(safe, 3),
        n_candidates=len(sel), n_storage_dropped=len(dropped),
        storage_dropped_stations="|".join(f"{base.station[j]} (swap {int(swap_at_T[j])} >= {C.STORAGE_MULT}x{act_arr[j]:g})" for j in dropped),
        actual_station=act_name, actual_code=act_code, actual_swap_t_utc=act_t,
        actual_dist_km=round(act_d, 3) if act_d == act_d else np.nan,
        actual_wait_at_T=int(wS.get(act_code, 0)) if act_code else np.nan,
        actual_swap_at_T=int(aS.get(act_code, 0)) if act_code else np.nan,
        actual_is_base=bool(act_code in set(bcode)) if act_code else False,
        wait_snapshot_utc=wT, avail_snapshot_utc=aT))
E_ = pd.DataFrame(ev_rows); Cd = pd.DataFrame(cand_rows, columns=["bms_id","station_code","station","m_dist","swap_batt","people_wait"])
E_.to_csv(f"{C.INTER}/events.csv", index=False); Cd.to_csv(f"{C.INTER}/candidates_long.csv", index=False)
print(f"events {len(E_):,} | with actual swap {E_.actual_code.notna().sum():,} | actual at base {E_.actual_is_base.sum():,} | candidate rows {len(Cd):,} | {time.time()-t0:.0f}s")
print("events with 0 candidates:", int((E_.n_candidates == 0).sum()))
print(f"warehouse filter: {int((E_.n_storage_dropped > 0).sum()):,} events had >=1 warehouse removed; {int(E_.n_storage_dropped.sum()):,} station removals in total")

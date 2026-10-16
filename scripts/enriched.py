# ENRICHED FILE — enriched.csv in the USUAL layout (same columns as people_wait_every_15_mins/outputs/enriched.csv):
# wide rows, station_k = {name:{swap,wait}} nearest-first, actual swap + rule-based ideal station.
# Works for BOTH routes (RUN_NAME=learned or given): it reads outputs/<run>/model_params.json for the scored_rec_* columns.
# Candidates = ALL stations within max range (MEGA included) minus warehouses (n_storage_dropped / storage_dropped_stations come from stage 01).
import json, numpy as np, pandas as pd
import config as C
P = json.load(open(f"{C.OUT}/model_params.json")); MU, SD, CF, IC = map(np.array, (P["mean"], P["std"], P["coef"], [P["intercept"]])); FEN = P["fences"]

ev = pd.read_csv(f"{C.INTER}/events.csv", parse_dates=["T_utc", "actual_swap_t_utc", "wait_snapshot_utc", "avail_snapshot_utc"])
cl = pd.read_csv(f"{C.INTER}/candidates_long.csv").merge(ev[["bms_id", "max_range_km"]], on="bms_id")
cl = cl[cl.m_dist <= cl.max_range_km].sort_values(["bms_id", "m_dist"])
G = {k: v for k, v in cl.groupby("bms_id")}
tv = pd.read_csv(f"{C.INTER}/travel_distance_per_battery.csv").set_index("bms_id")
tv = tv[tv.end_reason == "swap"]                  # complete rides only; swaps after the last ping (20:00 UTC) stay blank
path_map = tv.path_distance_km.to_dict()

def pick_ideal(soc, cands):
    rng, radius = C.MAX_RANGE(soc), C.reachable_km(soc)
    if not cands: return dict(name="", reason="no_snapshot", dist=np.nan, swap=np.nan, wait=np.nan, radius=round(radius, 2), max_range=round(rng, 2))
    safe = [c for c in cands if c[1] <= radius]; feas = [c for c in cands if c[1] <= rng]
    pk = lambda pool: min(pool, key=lambda c: C.cost_3feature(c[1], c[3], c[2]))
    guar = lambda pool: [c for c in pool if (c[2] - c[3]) >= 1]; stk = lambda pool: [c for c in pool if c[2] >= 1]
    if   guar(safe): c, reason = pk(guar(safe)), "guaranteed_swap"
    elif guar(feas): c, reason = pk(guar(feas)), "guaranteed_swap_at_risk"
    elif stk(safe):  c, reason = pk(stk(safe)),  "best_effort_stocked"
    elif stk(feas):  c, reason = pk(stk(feas)),  "best_effort_stocked_at_risk"
    elif feas:       c, reason = min(feas, key=lambda c: c[1]), "reachable_no_stock"
    else:            c, reason = min(cands, key=lambda c: c[1]), "strand_risk_nearest"
    return dict(name=c[0], reason=reason, dist=round(c[1], 3), swap=c[2], wait=c[3], radius=round(radius, 2), max_range=round(rng, 2))

rows, kmax = [], 0
for r in ev.itertuples():
    d = G.get(r.bms_id); soc = float(r.soc)
    cands = [] if d is None else list(zip(d.station.str.strip(), d.m_dist, d.swap_batt.astype(int), d.people_wait.astype(int)))
    kmax = max(kmax, len(cands))
    rec = {"bms_id": r.bms_id, "soc_at_low_point": soc, "time_at_low_point": r.T_utc, "low_lat": round(r.lat, 6), "low_lon": round(r.lon, 6),
           "max_range_km": r.max_range_km, "safe_radius_km": r.safe_radius_km, "n_reachable": len(cands),
           "nearest_station": cands[0][0] if cands else np.nan, "nearest_station_dist_km": cands[0][1] if cands else np.nan,
           "stations_reachable": "|".join(c[0] for c in cands), "stations_reachable_km": "|".join(f"{c[1]:.3f}" for c in cands)}
    # snapshots the swappable / waiting features were read from (same layout as the Kenya 21-Sept enriched.csv)
    rec["swap_snapshot_local"] = r.avail_snapshot_utc + pd.Timedelta(hours=C.UTC_OFFSET_H)     # available_batteries interval start, LOCAL
    rec["swap_snapshot_stale_min"] = round((r.T_utc - r.avail_snapshot_utc).total_seconds() / 60, 2)
    rec["wait_snapshot_utc"] = r.wait_snapshot_utc                                              # S3 people_waiting run_time, UTC
    rec["wait_snapshot_stale_min"] = round((r.T_utc - r.wait_snapshot_utc).total_seconds() / 60, 2)
    for k, (n, dist, s, w) in enumerate(cands, 1): rec[f"station_{k}"] = {n: {"swap": s, "wait": w}}
    actual = "" if pd.isna(r.actual_station) else str(r.actual_station).strip(); a = actual.lower()
    top = [{"rank": i+1, "name": n, "dist": dist, "swap": s, "wait": w} for i, (n, dist, s, w) in enumerate(cands)]
    chosen = next((t for t in top if t["name"].lower() == a), None)
    if not actual: rank = cs = cw = ""
    elif chosen is not None: rank, cs, cw = chosen["rank"], chosen["swap"], chosen["wait"]
    else: rank = "not reachable"; cs = cw = ""          # actual station is not among the candidates (outside range, or removed as a warehouse)
    ide = pick_ideal(soc, cands)
    # top pick by the scoring formula in model_params.json (learned OR given weights; reachable, swappable >= 1)
    pool = [c for c in cands if c[2] >= C.MIN_SWAP_SHOW]
    if pool:
        Xp = np.array([[min(max(c[1], FEN["m_dist"][0]), FEN["m_dist"][1]), min(max(c[2], FEN["swap_batt"][0]), FEN["swap_batt"][1]),
                        min(max(c[3], FEN["people_wait"][0]), FEN["people_wait"][1])] for c in pool])
        pr = 1 / (1 + np.exp(-(IC[0] + ((Xp - MU) / SD) @ CF))); j = int(np.argmax(pr)); sc_ = dict(zip(("station", "dist", "swap", "wait"), pool[j])); sc_["prob"] = round(float(pr[j]), 4)
    else: sc_ = dict(station="", dist=np.nan, swap=np.nan, wait=np.nan, prob=np.nan)
    rec.update({"actual_swap_station": actual, "swap_time": r.actual_swap_t_utc, "dist_travelled_to_swap_km": path_map.get(r.bms_id, np.nan),
        "straight_dist_to_swap_km": r.actual_dist_km, "chosen_rank": rank, "chosen_swap_at_T": cs, "chosen_wait_at_T": cw,
        "final_ideal_swap_station": ide["name"], "ideal_reason": ide["reason"], "ideal_dist_km": ide["dist"], "ideal_swap": ide["swap"],
        "ideal_wait": ide["wait"], "reachable_radius_km": ide["radius"],
        "ideal_matches_actual": ide["name"].lower() == a and a != "",
        "scored_rec_station": sc_["station"], "scored_rec_prob": sc_["prob"], "scored_rec_dist_km": sc_["dist"], "scored_rec_swap": sc_["swap"],
        "scored_rec_wait": sc_["wait"], "scored_rec_matches_actual": sc_["station"].lower() == a and a != "", "n_storage_dropped": int(r.n_storage_dropped), "storage_dropped_stations": r.storage_dropped_stations if isinstance(r.storage_dropped_stations, str) else ""})
    rows.append(rec)
for rec in rows:
    for k in range(1, kmax + 1): rec.setdefault(f"station_{k}", {})
df = pd.DataFrame(rows).sort_values(["time_at_low_point", "bms_id"]).reset_index(drop=True)
df.to_csv(f"{C.OUT}/enriched.csv", index=False)
print(f"-> {C.OUT}/enriched.csv  ({len(df):,} rows, {df.shape[1]} cols, up to {kmax} candidate cols)  ideal==actual {df.ideal_matches_actual.mean():.1%}")
print(f"dist_travelled_to_swap_km filled for {df.dist_travelled_to_swap_km.notna().sum():,} / {len(df):,} rows (median {df.dist_travelled_to_swap_km.median():.2f} km)")
print("ideal_reason:", df.ideal_reason.value_counts().to_dict())

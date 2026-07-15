# ===========================================================================
# 04_enrich_and_ideal.py  —  attach the actual swap + a verdict to each event,
# then pick the IDEAL station using the 3-feature cost (distance, swappable
# batteries, people waiting).  Ported from the verified enrich_p95_90.py with
# the utilisation code path DELETED (genuinely 3-feature; no capacity file used).
#
# *** MANDATORY STORAGE FILTER — DO NOT REMOVE ***
# A candidate whose swappable count at T is >= 5 x its "max working batteries"
# (from the capacity file) is acting as a battery WAREHOUSE, not a swap point,
# and MUST be dropped from consideration (see config.is_storage).  Example:
# Jumia Warehouse has 13 max working batteries, so it is dropped whenever its
# swappable count exceeds 65.  Without this the model funnels everyone to one
# warehouse.  This stage BOTH applies the filter to every decision AND records
# it in the enriched file: each station cell carries a "storage" flag, and two
# columns (n_storage_dropped, storage_dropped_stations) log what was excluded,
# so the detail can never be silently lost on a rebuild.
#
# In : intermediate/candidates_with_wait_p95_90.csv, intermediate/travel_distance_cached.csv
# # Out: outputs/enriched.csv
#
# Max working batteries you will get from the file station_capacity_utilisation present in inputs folder
# ===========================================================================
import ast
import numpy as np, pandas as pd
import config as C

NSTAT = None
def station_cols(df):
    idx = [int(c.split("_")[1]) for c in df.columns if c.startswith("station_") and c.split("_")[1].isdigit()]
    return max(idx) if idx else 0

def candidates(row):
    kms = str(row.stations_within_10km_km).split("|"); out = []
    for i in range(1, NSTAT + 1):
        cell = row.get(f"station_{i}")
        if not isinstance(cell, str) or cell.strip() in ("{}", ""): continue
        try:
            (name, v), = ast.literal_eval(cell).items(); dist = float(kms[i-1])
        except (ValueError, SyntaxError, IndexError): continue
        nm, sw = name.strip(), int(v["swap"])
        if C.is_storage(nm, sw): continue          # drop warehouse/storage stations
        out.append((nm, dist, sw, int(v["wait"])))
    return out

def pick_ideal(row):
    soc = float(row.soc_at_low_point); rng = C.MAX_RANGE(soc); radius = C.reachable_km(soc)
    cands = candidates(row)
    if not cands:
        return dict(name="", reason="no_snapshot", dist=np.nan, swap=np.nan, wait=np.nan,
                    radius=round(radius, 2), max_range=round(rng, 2))
    safe = [c for c in cands if c[1] <= radius]; feas = [c for c in cands if c[1] <= rng]
    pick = lambda pool: min(pool, key=lambda c: C.cost_3feature(c[1], c[3], c[2]))
    guar = lambda pool: [c for c in pool if (c[2] - c[3]) >= 1]      # a battery left after the queue
    stk  = lambda pool: [c for c in pool if c[2] >= 1]              # merely has stock
    if   guar(safe): (name, dist, swap, wait), reason = pick(guar(safe)), "guaranteed_swap"
    elif guar(feas): (name, dist, swap, wait), reason = pick(guar(feas)), "guaranteed_swap_at_risk"
    elif stk(safe):  (name, dist, swap, wait), reason = pick(stk(safe)), "best_effort_stocked"
    elif stk(feas):  (name, dist, swap, wait), reason = pick(stk(feas)), "best_effort_stocked_at_risk"
    elif feas:       (name, dist, swap, wait), reason = min(feas, key=lambda c: c[1]), "reachable_no_stock"
    else:            (name, dist, swap, wait), reason = min(cands, key=lambda c: c[1]), "strand_risk_nearest"
    return dict(name=name, reason=reason, dist=round(dist, 3), swap=swap, wait=wait,
                radius=round(radius, 2), max_range=round(rng, 2))

def enrich_base(af):
    sw = pd.read_csv(C.SWAP_FILE); sw = sw[sw["Country"] == "Uganda"].copy()
    sw["bms"] = sw["Incoming Battery OEM"].astype(str).str.strip()
    sw["t"] = pd.to_datetime(sw["Swap Date"], errors="coerce")
    sw = sw.sort_values("t").groupby("bms").first()
    station_map = sw["Station"].to_dict(); time_map = sw["t"].to_dict()
    tv = pd.read_csv(C.TRAVEL_CACHED).set_index("bms_id")
    path_map = tv["path_distance_km"].to_dict(); straight_map = tv["straight_distance_km"].to_dict()
    enr = []
    for _, r in af.iterrows():
        top = [{"rank": i+1, "name": n, "dist": d, "swap": s, "wait": w}
               for i, (n, d, s, w) in enumerate(candidates(r))]
        full_names = [n.strip() for n in str(r.stations_within_10km).split("|")]
        actual = str(station_map.get(r.bms_id, "")).strip(); a = actual.lower()
        chosen = next((t for t in top if t["name"].strip().lower() == a), None)
        full_rank = next((i+1 for i, n in enumerate(full_names) if n.lower() == a), None)
        nearest = top[0] if top else None
        alts = [t for t in top if t["swap"] > 0]
        best = sorted(alts, key=lambda t: (t["wait"], t["dist"]))[0] if alts else None
        soc = r.soc_at_low_point
        if not actual:
            rank = cs = cw = ""; verdict = "No swap record for this battery."
        elif chosen is not None:
            rank = chosen["rank"]; cs = chosen["swap"]; cw = chosen["wait"]
            if soc <= 5: verdict = f"Urgent (SOC {soc:.0f}%) — #{rank} ({cs}/{cw})."
            elif rank == 1 and cs > 0: verdict = f"Optimal — nearest with stock ({cs}/{cw})."
            elif rank > 1 and nearest and (nearest['wait'] > 0 or nearest['swap'] == 0) and cs > 0 and cw <= nearest['wait']:
                verdict = f"Smart — skipped nearest for #{rank} ({cs}/{cw})."
            elif (cs == 0 or cw >= 3) and best and best['dist'] <= chosen['dist']+1 and (best['wait'] < cw or cs == 0):
                verdict = f"Sub-optimal — #{rank} ({cs}/{cw}); better {best['name']} ({best['swap']}/{best['wait']})."
            else: verdict = f"Reasonable — #{rank} ({cs}/{cw})."
        elif full_rank is not None:
            rank = full_rank; cs = cw = ""; verdict = f"Chosen is candidate #{full_rank} (beyond snapshot)."
        else:
            rank = "not reachable"; cs = cw = ""; verdict = "Chosen station outside the reachable set."
        enr.append({**r.to_dict(),
            "actual_swap_station": actual, "swap_time": time_map.get(r.bms_id),
            "dist_travelled_to_swap_km": path_map.get(r.bms_id),
            "straight_dist_to_swap_km": straight_map.get(r.bms_id),
            "chosen_rank": rank, "chosen_swap_at_T": cs, "chosen_wait_at_T": cw, "verdict": verdict})
    return pd.DataFrame(enr)

def add_ideal(df):
    res = df.apply(lambda r: pick_ideal(r), axis=1, result_type="expand")
    df = df.copy()
    df["final_ideal_swap_station"] = res["name"]; df["ideal_reason"] = res["reason"]
    df["ideal_dist_km"] = res["dist"]; df["ideal_swap"] = res["swap"]; df["ideal_wait"] = res["wait"]
    df["max_range_km"] = res["max_range"]; df["reachable_radius_km"] = res["radius"]
    df["ideal_matches_actual"] = (df["final_ideal_swap_station"].str.strip().str.lower()
                                  == df["actual_swap_station"].astype(str).str.strip().str.lower())
    return df.sort_values(["time_at_low_point", "bms_id"]).reset_index(drop=True)

def annotate_storage(out):
    """Record the storage filter IN the enriched file so it can't be lost:
    add a 'storage' flag (1/0) inside every station cell and two summary columns."""
    stcols = [f"station_{i}" for i in range(1, NSTAT + 1) if f"station_{i}" in out.columns]
    dropped_names, dropped_counts = [], []
    new_cols = {c: [] for c in stcols}
    for _, r in out.iterrows():
        dropped = []
        for c in stcols:
            cell = r[c]
            if not isinstance(cell, str) or cell.strip() in ("{}", ""):
                new_cols[c].append({}); continue
            try:
                (name, v), = ast.literal_eval(cell).items()
            except (ValueError, SyntaxError):
                new_cols[c].append(cell); continue
            nm, sw, wt = name.strip(), int(v["swap"]), int(v["wait"])
            store = 1 if C.is_storage(nm, sw) else 0
            if store: dropped.append(nm)
            new_cols[c].append({nm: {"swap": sw, "wait": wt, "storage": store}})
        dropped_names.append("|".join(dropped)); dropped_counts.append(len(dropped))
    for c in stcols: out[c] = new_cols[c]
    out["n_storage_dropped"] = dropped_counts
    out["storage_dropped_stations"] = dropped_names
    return out

def main():
    global NSTAT
    af = pd.read_csv(C.WIDE_WAIT, parse_dates=["time_at_low_point"]); NSTAT = station_cols(af)
    af = af.rename(columns={"stations_reachable": "stations_within_10km",
                            "stations_reachable_km": "stations_within_10km_km",
                            "n_reachable": "n_stations_within_10km"})
    out = add_ideal(enrich_base(af))
    out = annotate_storage(out)
    out.to_csv(C.ENRICHED, index=False)
    print(f"-> {C.ENRICHED}  ({len(out)} rows)  ideal==actual {out.ideal_matches_actual.mean():.1%}")
    print("   ideal_reason:", out.ideal_reason.value_counts().to_dict())
    print(f"   storage rows flagged: {(out.n_storage_dropped>0).sum()} events had >=1 storage candidate dropped; "
          f"{int(out.n_storage_dropped.sum())} storage cells flagged total")

if __name__ == "__main__":
    main()

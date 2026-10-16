# STAGE 03 — 100% adoption, DYNAMIC (capacity-aware) simulation.
# Riders are processed in event-time order; every rider follows the model's rank-1 station, where the model
# sees the LIVE state the earlier redirected riders have created:
#   wait_eff(s,T)  = S3 snapshot wait(s,T) + Delta_q(s,T)       (floored at 0)
#   stock_eff(s,T) = available_80_plus(s, T) - (policy riders sent to s in this 15-min bin
#                                               - riders who actually swapped at s in this bin)   (needs >= 1)
#   Delta_q = fluid backlog of policy-assigned riders  MINUS  fluid backlog of the riders' actual-station choices;
#             each backlog gets +1 per arrival and drains at mu(s) = observed swaps/min at s in the peak window.
# POPULATION = riders whose actual swap station is in the country's master list (MEGA-SWAP included). Riders whose station is not in the master list are left untouched.
# Riders already in the S3 snapshot stay in it; only the DIFFERENCE the policy makes is added, so staying put = no change.
# BEFORE = S3 wait at the rider's actual station at T.   AFTER = wait_eff at the recommended station at T.
# STATIC (first-order) column = recommended station's raw snapshot wait; ignores herding; shown only as an upper bound.
import json, numpy as np, pandas as pd
import config as C

P = json.load(open(f"{C.OUT}/model_params.json"))
mean, std, coef, ic = np.array(P["mean"]), np.array(P["std"]), np.array(P["coef"]), P["intercept"]
FE, fen = P["features"], P["fences"]
ev = pd.read_csv(f"{C.INTER}/events.csv", parse_dates=["T_utc"])
ev = ev[ev.actual_code.notna() & ev.actual_wait_at_T.notna() & ev.actual_is_base].sort_values(["T_utc", "bms_id"]).reset_index(drop=True)
cd = pd.read_csv(f"{C.INTER}/candidates_long.csv").merge(ev[["bms_id", "max_range_km"]], on="bms_id")
cd = cd[(cd.swap_batt >= C.MIN_SWAP_SHOW) & (cd.m_dist <= cd.max_range_km)]

# service rate per station (swaps/min in the peak window)
m = C.load_master(); a = pd.read_csv(C.AVAIL); a = a[a.level == "station"]
n2c = {C.norm(n): c for n, c in zip(a.station_name, a.station_id)}; n2c.update({C.norm(n): c for n, c in zip(m.station, m.station_code)})
sw = pd.read_csv(C.SWAPS, usecols=["Swap Date", "Station"]); sw["t"] = pd.to_datetime(sw["Swap Date"])
sw = sw[(sw.t >= C.PEAK_START_UTC) & (sw.t < C.PEAK_END_UTC)]
mu_by = (sw.Station.map(lambda x: n2c.get(C.norm(x))).value_counts() / ((C.PEAK_END_UTC - C.PEAK_START_UTC).total_seconds() / 60.0)).to_dict()   # swaps per minute
MU_FLOOR = 0.02
codes = sorted(set(cd.station_code) | set(ev.actual_code)); ix = {c: i for i, c in enumerate(codes)}
mu = np.array([max(mu_by.get(c, 0), MU_FLOOR) for c in codes])
bp, ba = np.zeros(len(codes)), np.zeros(len(codes))          # fluid backlogs: policy world / actual world
cp, ca = np.zeros(len(codes)), np.zeros(len(codes))          # per-15-min-bin arrival counts
g = {k: v for k, v in cd.groupby("bms_id")}
prev_t, prev_bin = None, None; res = []
for r in ev.itertuples():
    T = r.T_utc; b = T.floor("15min")
    if prev_t is not None:
        dt = (T - prev_t).total_seconds() / 60.0
        bp, ba = np.maximum(bp - mu * dt, 0), np.maximum(ba - mu * dt, 0)
    if b != prev_bin: cp[:] = 0; ca[:] = 0
    prev_t, prev_bin = T, b
    ai = ix[r.actual_code]; rec = None
    d = g.get(r.bms_id)
    if d is not None:
        si = d.station_code.map(ix).values
        wait_eff = np.maximum(d.people_wait.values + bp[si] - ba[si], 0)
        stock_eff = d.swap_batt.values - (cp[si] - ca[si])
        ok = stock_eff >= 1
        if ok.any():
            X = np.column_stack([d.m_dist.values.clip(*fen[FE[0]]), stock_eff.clip(*fen[FE[1]]), wait_eff.clip(*fen[FE[2]])])
            z = ic + ((X - mean) / std) @ coef; z = np.where(ok, z, -np.inf); j = int(np.argmax(z))
            rec = dict(rec_code=d.station_code.values[j], rec_station=d.station.values[j], rec_dist_km=d.m_dist.values[j],
                       rec_swap_eff=float(stock_eff[j]), rec_wait_static=int(d.people_wait.values[j]), rec_wait_dynamic=float(wait_eff[j]))
    if rec is None:      # no feasible recommendation: rider keeps actual choice, no change to the system
        rec = dict(rec_code=r.actual_code, rec_station=r.actual_station, rec_dist_km=r.actual_dist_km, rec_swap_eff=np.nan,
                   rec_wait_static=r.actual_wait_at_T, rec_wait_dynamic=r.actual_wait_at_T)
    ri = ix[rec["rec_code"]]; bp[ri] += 1; ba[ai] += 1; cp[ri] += 1; ca[ai] += 1
    res.append({**dict(bms_id=r.bms_id, T_utc=T, T_local=r.T_local, soc=r.soc, actual_station=r.actual_station,
        actual_code=r.actual_code, actual_is_base=r.actual_is_base, actual_dist_km=r.actual_dist_km,
        before_wait=r.actual_wait_at_T), **rec})
r = pd.DataFrame(res)
r["moved"] = r.rec_code != r.actual_code
r["after_wait_static"] = np.where(r.moved, r.rec_wait_static, r.before_wait)
r["after_wait_dynamic"] = np.where(r.moved, r.rec_wait_dynamic, r.before_wait)
r["extra_km"] = r.rec_dist_km - r.actual_dist_km
r.to_csv(f"{C.OUT}/rider_level_100pct_adoption.csv", index=False)

def summ(d, label):
    b, s_, y = d.before_wait, d.after_wait_static, d.after_wait_dynamic
    aft = d.assign(x=np.where(d.moved, d.rec_code, d.actual_code)).x.value_counts(); bef = d.actual_code.value_counts()
    rows = [("Riders in population", len(d), len(d), len(d)),
        ("Riders redirected to a different station", 0, int(d.moved.sum()), int(d.moved.sum())),
        ("Avg people waiting per rider", b.mean(), s_.mean(), y.mean()),
        ("Total person-waits (sum over riders)", b.sum(), s_.sum(), y.sum()),
        ("% of riders facing a queue (>=1 person ahead)", 100*(b >= 1).mean(), 100*(s_ >= 1).mean(), 100*(y >= 1).mean()),
        ("Avg people waiting - redirected riders only", b[d.moved].mean(), s_[d.moved].mean(), y[d.moved].mean()),
        ("Max riders sent to one station (4h)", bef.max(), aft.max(), aft.max()),
        ("Avg extra distance, redirected riders (km, straight-line)", 0, d[d.moved].extra_km.mean(), d[d.moved].extra_km.mean())]
    S = pd.DataFrame(rows, columns=["metric", "before_actual", "after_static_upper_bound", "after_dynamic_HEADLINE"])
    red = S.metric.str.contains("people waiting|person-waits|queue")
    S["reduction_pct_dynamic"] = np.where(red, 100*(S.before_actual - S.after_dynamic_HEADLINE)/S.before_actual, np.nan)
    S["reduction_pct_static"] = np.where(red, 100*(S.before_actual - S.after_static_upper_bound)/S.before_actual, np.nan)
    S.insert(0, "population", label); return S.round(3)

SUM = summ(r, "Riders who actually swapped at a station in the master list (MEGA-SWAP included; warehouses removed from the candidates)")
SUM.to_csv(f"{C.OUT}/people_waiting_reduction_100pct_adoption.csv", index=False)
rc = r.assign(x=np.where(r.moved, r.rec_code, r.actual_code), w=r.after_wait_dynamic)
st = pd.DataFrame({"riders_actual": r.groupby("actual_code").size(), "avg_wait_faced_before": r.groupby("actual_code").before_wait.mean()}) \
       .join(pd.DataFrame({"riders_after": rc.groupby("x").size(), "avg_wait_faced_after_dynamic": rc.groupby("x").w.mean()}), how="outer")
st["riders_actual"] = st.riders_actual.fillna(0); st["riders_after"] = st.riders_after.fillna(0)
names = {**dict(zip(r.actual_code, r.actual_station)), **dict(zip(r.rec_code, r.rec_station))}
st.insert(0, "station", st.index.map(names)); st["net_change_riders"] = st.riders_after - st.riders_actual
st = st.sort_values("riders_after", ascending=False).round(2); st.to_csv(f"{C.OUT}/station_load_before_after.csv")
with pd.ExcelWriter(f"{C.OUT}/people_waiting_reduction_100pct_adoption.xlsx") as xl:
    pd.DataFrame({"info": ["Peak window", "Data day", "Candidates", "Recommendation", "BEFORE", "AFTER dynamic (headline)", "AFTER static",
        "Service rate", "Time zones"],
        "value": [f"{C.PEAK_LOCAL[0]}:00-{C.PEAK_LOCAL[1]}:00 local = {C.PEAK_START_UTC:%H:%M}-{C.PEAK_END_UTC:%H:%M} UTC", f"{C.COUNTRY} {C.DAY:%Y-%m-%d}", f"ALL master stations ({len(m)}, incl. {int(m.is_mega.sum())} MEGA-SWAP) minus warehouses (swappable >= {C.STORAGE_MULT}x active batteries at event time); population = riders who actually swapped at a station in the master list",
        "rank-1 of the 3-feature scoring model (weights in model_params.json: distance, swappable batteries, people waiting), re-scored live per rider",
        "S3 people_waiting at the station the rider actually used, latest snapshot <= low-SOC event time",
        "queue the rider would face at the recommended station = S3 snapshot + net effect of earlier redirected riders (fluid queue), stock also decremented",
        "recommended station's raw S3 snapshot; ignores herding - optimistic upper bound only",
        "each station drains at its observed swaps/min in the peak window (floor 0.02/min)", "pings/swaps/S3 = UTC; available_batteries = local (shifted -" + str(C.UTC_OFFSET_H) + "h)"]}).to_excel(xl, sheet_name="Notes", index=False)
    SUM.to_excel(xl, sheet_name="Summary", index=False); st.to_excel(xl, sheet_name="Station_load")
    r.to_excel(xl, sheet_name="Rider_level", index=False)
pd.set_option("display.width", 250); print(SUM.drop(columns=["reduction_pct_static"]).to_string(index=False))
print("top recipient stations:", rc[rc.moved].rec_station.value_counts().head(5).to_dict())

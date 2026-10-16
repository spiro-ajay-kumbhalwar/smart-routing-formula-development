# STAGE 07 — the SUMMARY WORKBOOK of one route (before / after at 100 % adoption), built from the stage-03 outputs.
#   reads  : outputs/<country>_<day>/<RUN_NAME>/rider_level_100pct_adoption.csv, station_load_before_after.csv  and  model_params.json
#   writes : outputs/<country>_<day>/<RUN_NAME>/summary_learned_weights.xlsx   (Route B)
#            outputs/<country>_<day>/<RUN_NAME>/summary_given_weights.xlsx     (Route A)   <- route is detected from model_params.json
# Run it once per route, after 03:   RUN_NAME=learned python 07_build_summary.py   and   RUN_NAME=given python 07_build_summary.py
#
# Sheets:  1_Waiting_static   avg / total people waiting before vs after (STATIC = optimistic upper bound)
#          2_Distance         straight-line distance before vs after
#          3_Score_formula    the scoring formula (winsor fences, mean, std, coefficients, weight shares)
#          4_Before_wait_method   how the "before" waiting figure is obtained
#          5_Waiting_summary  headline numbers (incl. the dynamic / load-aware figure)
#          6_Queue_distribution   riders by queue-length bucket, before vs after (static)
#          7_By_hour          by local hour
#          8_By_actual_station    which stations contribute most to the "before" waiting
#          9_Example_riders   25 riders sampled at random (fixed seed 2), in time order
#          10_All_riders      every rider (= rider_level_100pct_adoption.csv)
#          11_Station_load    riders per station before vs after + the wait they face = the HERDING CHECK (= station_load_before_after.csv)
# DATA CAVEAT: if the active-batteries data is missing (only max-working-batteries available) the simulation behind these
# numbers is not reliable - see README "Data caveat".
#
# Options:  --out-dir PATH   read a run folder other than outputs/<country>_<day>/<RUN_NAME>
#           --out-file PATH  write the workbook somewhere else
import argparse, json, os
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
import config as C

ap = argparse.ArgumentParser(description="Build the summary workbook of one route from the stage-03 outputs.")
ap.add_argument("--out-dir", default=C.OUT, help="run folder holding rider_level_100pct_adoption.csv + model_params.json (default: this run)")
ap.add_argument("--out-file", default=None, help="workbook path (default: <out-dir>/summary_<route>_weights.xlsx)")
a = ap.parse_args()
OUT = a.out_dir
_need = [f"{OUT}/rider_level_100pct_adoption.csv", f"{OUT}/station_load_before_after.csv", f"{OUT}/model_params.json"]
if not all(os.path.isfile(p) for p in _need):
    raise SystemExit("07_build_summary: missing stage-03 output(s):\n  " + "\n  ".join(p for p in _need if not os.path.isfile(p)) +
                     "\n  Run 02 (weights) and 03_simulate_100pct.py for this route first (RUN_NAME=" + C.RUN_NAME + "), or point --out-dir at a finished run folder.")
r = pd.read_csv(f"{OUT}/rider_level_100pct_adoption.csv", parse_dates=["T_local"])
P = json.load(open(f"{OUT}/model_params.json"))
GIVEN = "given_weight_shares" in P
ROUTE = "given" if GIVEN else "learned"
XLSX = a.out_file or f"{OUT}/summary_{ROUTE}_weights.xlsx"

n = len(r); b, s, d = r.before_wait, r.after_wait_static, r.after_wait_dynamic
mv = r[r.moved]
peak_local = f"{C.PEAK_LOCAL[0]}:00-{C.PEAK_LOCAL[1]}:00"; peak_utc = f"{C.PEAK_START_UTC:%H:%M}-{C.PEAK_END_UTC:%H:%M}"
if GIVEN:
    sh = P["given_weight_shares"]; WLABEL = "GIVEN weights " + " / ".join(f"{sh[f] * 100:.1f}" for f in P["features"])
    FTITLE = "GIVEN weights (distance {:.1f}%, swappable {:.1f}%, waiting {:.1f}%)".format(*(sh[f] * 100 for f in P["features"]))
else:
    WLABEL = "learned weights"; FTITLE = f"learned weights (peak {C.PEAK_LOCAL[0]}-{C.PEAK_LOCAL[1]} local, all stations of the country minus warehouses)"
pct = lambda before, after: f"{(before - after) / before * 100:.1f}%"        # reduction in %, shown positive
chg = lambda before, after: f"{(after - before) / before * 100:.1f}%"        # change in %, signed

wb = Workbook(); wb.remove(wb.active)
def sheet(name, rows, widths=None, bold_rows=(1,)):
    ws = wb.create_sheet(name)
    for row in rows: ws.append(list(row))
    for i in bold_rows:
        for c in ws[i]: c.font = Font(bold=True)
    for col, w in (widths or {}).items(): ws.column_dimensions[col].width = w
    return ws
def frame(name, df, widths=None):
    df = df.copy()
    sheet(name, [list(df.columns)] + [[(None if (isinstance(v, float) and np.isnan(v)) else (v.to_pydatetime() if isinstance(v, pd.Timestamp) else (v.item() if hasattr(v, "item") else v))) for v in row] for row in df.itertuples(index=False, name=None)], widths)

# 1 ---- waiting, static
sheet("1_Waiting_static", [
    (f"People waiting per rider - 100% adoption, STATIC upper bound ({WLABEL})",), (),
    ("Metric", "Before", "After", "Change", "Change %"),
    ("Avg people waiting per rider", round(b.mean(), 2), round(s.mean(), 2), round(s.mean() - b.mean(), 2), pct(b.mean(), s.mean())),
    ("Total person-waits (sum over riders)", int(b.sum()), int(s.sum()), int(s.sum() - b.sum()), pct(b.sum(), s.sum())), (),
    (f"Population: {n:,} riders who swapped at a station in the master list, peak {peak_local} local ({peak_utc} UTC), {C.DAY:%d %b %Y}.",),
    ("Static = the recommended station's raw S3 snapshot queue; ignores crowding from other redirected riders, so it is a best-case upper bound.",)],
    {"A": 42, "B": 12, "C": 12, "D": 12}, bold_rows=(1, 3))
# 2 ---- distance
ad, rd = r.actual_dist_km, r.rec_dist_km
sheet("2_Distance", [
    (f"Distance from low-SOC point to swap station - 100% adoption ({'GIVEN weights' if GIVEN else 'learned weights'})",), (),
    ("Metric", "Before (actual station)", "After (recommended)", "Change %"),
    ("Avg distance, all riders (km)", round(ad.mean(), 2), round(rd.mean(), 2), chg(ad.mean(), rd.mean())),
    ("Median distance, all riders (km)", round(ad.median(), 2), round(rd.median(), 2), chg(ad.median(), rd.median())),
    ("Avg distance, redirected riders only (km)", round(mv.actual_dist_km.mean(), 2), round(mv.rec_dist_km.mean(), 2), chg(mv.actual_dist_km.mean(), mv.rec_dist_km.mean())),
    ("Riders redirected", 0, int(r.moved.sum()), None),
    ("% of redirected sent FARTHER than actual", None, f"{(mv.extra_km > 0).mean() * 100:.0f}%", None), (),
    ("Straight-line (haversine) km from the event point, not road distance. Riders who stay put keep their actual distance.",)],
    {"A": 46, "B": 24, "C": 22, "D": 12}, bold_rows=(1, 3))
# 3 ---- score formula
FE, coef, ic = P["features"], P["coef"], P["intercept"]; share = np.abs(coef) / np.abs(coef).sum()
rows = [(f, round(P["fences"][f][0], 3), round(P["fences"][f][1], 3), round(P["mean"][i], 4), round(P["std"][i], 4), round(coef[i], 4), f"{share[i] * 100:.1f}%") for i, f in enumerate(FE)]
fmt = (lambda x: repr(round(x, 4))) if GIVEN else (lambda x: f"{x:.4f}")
nm = {"m_dist": "dist", "swap_batt": "swap", "people_wait": "wait"}
eq = f"3. s = {fmt(ic)} + " + " + ".join(f"({fmt(coef[i])})*z_{nm.get(f, f)}" for i, f in enumerate(FE))
last = ("Coefficients are the GIVEN weight shares with signs (not learned): shorter distance, more swappable batteries and fewer people waiting are better. "
        "Only relative weights affect the ranking; mean/std come from this day's peak data.") if GIVEN else \
       "Signs: shorter distance, more swappable batteries and fewer people waiting are better.  m_dist=distance km, swap_batt=available 80%+ batteries, people_wait=S3 people waiting."
sheet("3_Score_formula", [(f"Scoring formula - {FTITLE}",), (),
    ("Feature", "Winsor low", "Winsor high", "Mean", "Std", "Coefficient" if GIVEN else "Coefficient (std.)", "Weight share"), *rows,
    ("intercept", None, None, None, None, round(ic, 4) if not GIVEN else (0 if ic == 0 else round(ic, 4)), None), (),
    ("1. Clip each raw value to its winsor fences.   2. z_j = (x_j - mean_j) / std_j",), (eq,),
    ("4. score = 1 / (1 + e^(-s)).  Recommend the reachable station with the highest score (needs >= 1 swappable battery, within max range).",), (last,)],
    {"A": 22, "B": 12, "C": 12, "D": 10}, bold_rows=(1, 3))
# 4 ---- method
sheet("4_Before_wait_method", [("step", "what"),
    (1, f"Population: riders whose first ping with SOC<=20 falls in {peak_local} local ({peak_utc} UTC), swap found within 3h, and actual swap at a station in the master list (MEGA-SWAP included; warehouses removed from the candidates)"),
    (2, "Actual station = station of the rider's first swap after the event (swap log)"),
    (3, "before_wait = latest S3 people_waiting snapshot at or before event time T for that station (no row in snapshot = 0)"),
    (4, "Avg before = mean(before_wait) over all riders -> the 'before' figure"),
    (5, "After (static upper bound) = recommended station's raw S3 snapshot queue at T; not redirected riders keep before_wait"),
    (6, "Haversine distance is NOT used in the waiting figure; it only feeds the m_dist feature and the before/after distance table")])
# 5 ---- headline
sheet("5_Waiting_summary", [("metric", "value"), ("Riders in population", n), ("Avg people waiting - before", float(b.mean())),
    ("Avg people waiting - after (static upper bound)", float(s.mean())), ("Avg people waiting - after (load-aware)", float(d.mean())),
    ("Riders redirected", int(r.moved.sum())), ("Riders facing >=1 queue - before", float((b >= 1).mean())), ("Riders facing >=1 queue - after (static)", float((s >= 1).mean())),
    ("Sum of before_wait", int(b.sum())), ("Median before_wait", float(b.median()) if b.median() % 1 else int(b.median())), ("Max before_wait", int(b.max()))])
# 6 ---- queue buckets
labels = ["0", "1-2", "3-5", "6-10", "11-20", "21+"]; bins = [-1, 0, 2, 5, 10, 20, np.inf]
bc = pd.cut(b, bins, labels=labels).value_counts().reindex(labels).astype(int); sc = pd.cut(s, bins, labels=labels).value_counts().reindex(labels).astype(int)
frame("6_Queue_distribution", pd.DataFrame({"before_wait_bucket": labels, "riders_before": bc.values, "riders_after_static": sc.values,
                                            "share_before": bc.values / n, "share_after_static": sc.values / n}))
# 7 ---- by hour
r["hour_local"] = r.T_local.dt.hour
h = r.groupby("hour_local").agg(riders=("bms_id", "size"), avg_before=("before_wait", "mean"), avg_after_static=("after_wait_static", "mean"),
                                avg_after_load_aware=("after_wait_dynamic", "mean"), redirected=("moved", "sum")).reset_index()
h["redirected"] = h.redirected.astype(int); frame("7_By_hour", h)
# 8 ---- by actual station
st = r.groupby("actual_code").agg(actual_station=("actual_station", "first"), riders=("bms_id", "size"), avg_before_wait=("before_wait", "mean")).reset_index()
st["contribution_to_avg"] = st.riders * st.avg_before_wait / n
frame("8_By_actual_station", st.sort_values("contribution_to_avg", ascending=False))
# 9 ---- examples
ex = r.sample(min(25, n), random_state=2).sort_index()
frame("9_Example_riders", ex[["bms_id", "T_local", "actual_station", "actual_code", "before_wait", "actual_dist_km", "rec_station", "rec_code", "rec_dist_km",
                              "rec_wait_static", "rec_wait_dynamic", "moved", "extra_km"]])
# 10 ---- all riders
frame("10_All_riders", r.drop(columns=["hour_local"]))
# 11 ---- station load (herding check): riders per station before vs after, from stage 03
sl = pd.read_csv(f"{OUT}/station_load_before_after.csv")
frame("11_Station_load", sl.sort_values("riders_after", ascending=False))

os.makedirs(os.path.dirname(os.path.abspath(XLSX)), exist_ok=True)
wb.save(XLSX)
print(f"-> {XLSX}   ({ROUTE} weights, {n:,} riders)")
print(f"   avg people waiting: before {b.mean():.3f} | after static {s.mean():.3f} ({(s.mean() / b.mean() - 1) * 100:+.1f}%) | after load-aware {d.mean():.3f} ({(d.mean() / b.mean() - 1) * 100:+.1f}%)")

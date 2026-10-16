# STAGE 02 (ALREADY-LEARNED WEIGHTS route) — scoring formula with weights taken from
#   already_learned_weights/Weight_Share_Summary_21_25_Sept_2026.xlsx   (no learning here).
#   score = sigmoid( 0 + sum_j beta_j * z_j ),  z_j = (clip(x_j) - mean_j)/std_j
#   beta = signed shares: distance NEGATIVE, swappable batteries POSITIVE, people waiting NEGATIVE.
# Scale of beta / intercept cannot change which station ranks first (same intercept for every candidate of a rider,
# sigmoid is monotonic) - only the relative weights and the standardisation matter.
# mean/std/winsor fences come from THIS run's peak candidate pool (reachable, swappable>=1), same recipe as 02_learn_weights.py.
#
# Pick the weights with arguments:
#   python 02_params_from_given_weights.py --list
#   python 02_params_from_given_weights.py --country Rwanda --scope peak --source avg_21_25
#   python 02_params_from_given_weights.py --country Kenya  --scope full --source 2026-09-23
#   python 02_params_from_given_weights.py --country Uganda --scope peak --source uganda_22jun_recalculated
import argparse, json, os, datetime as dt
import numpy as np, pandas as pd, openpyxl
import config as C

XLSX = os.path.join(C.ROOT, "already_learned_weights", "Weight_Share_Summary_21_25_Sept_2026.xlsx")
FE = ["m_dist", "swap_batt", "people_wait"]
SIGN = {"m_dist": -1, "swap_batt": +1, "people_wait": -1}
SOURCES_HELP = ("avg_21_25 (5-day average) | 2026-09-21 ... 2026-09-25 (one day) | "
                "uganda_22jun_recalculated | uganda_22jun_old  (the two 22-June options: Uganda, peak only)")

def _num(v):
    """Excel cell -> share in [0,1]; accepts 0.262 or the text '56.3%'."""
    if v is None: return None
    if isinstance(v, str): v = float(v.strip().rstrip("%")) / 100.0
    return float(v)

def read_weight_table(path):
    """-> {(country, scope, source): (dist, swap, wait)} parsed from the sheet layout:
       country blocks of 5 dated rows + an 'Average' row (full-day shares in cols C-E, peak-hours shares in cols G-I),
       then an 'Old Weights' row and a 'Recalculated weights ...' row for Uganda 22 June (peak columns)."""
    rows = list(openpyxl.load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True))
    T, country, section = {}, None, "sept"
    for r in rows[2:]:
        a, b = r[0], r[1]
        if a is None: continue
        if isinstance(a, str) and a.startswith("Old Weights"): section = "old"; continue
        if isinstance(a, str) and a.startswith("Recalculated"): section = "recalc"; continue
        full, peak = [_num(x) for x in r[2:5]], [_num(x) for x in r[6:9]]
        if section == "sept":
            if a != "Average": country = a
            src = "avg_21_25" if a == "Average" else (b.strftime("%Y-%m-%d") if isinstance(b, (dt.datetime, dt.date)) else str(b))
            if None not in full: T[(country, "full", src)] = tuple(full)
            if None not in peak: T[(country, "peak", src)] = tuple(peak)
        else:
            src = "uganda_22jun_old" if section == "old" else "uganda_22jun_recalculated"
            if None not in peak: T[(a, "peak", src)] = tuple(peak)
    return T

ap = argparse.ArgumentParser(description="Build model_params.json from already-learned weight shares.")
ap.add_argument("--country", default=C.COUNTRY, help="Rwanda | Kenya | Uganda (default: COUNTRY from config.py)")
ap.add_argument("--scope", choices=["full", "peak"], help="full = full-day weights, peak = peak-hours weights")
ap.add_argument("--source", help=SOURCES_HELP)
ap.add_argument("--list", action="store_true", help="print every available combination and exit")
args = ap.parse_args()

T = read_weight_table(XLSX)
if args.list:
    print(f"Available weights in {os.path.basename(XLSX)}  (dist / swappable / waiting):")
    for (c, s, src), w in T.items(): print(f"  --country {c:<7} --scope {s:<4} --source {src:<26} {w[0]:.3f} / {w[1]:.3f} / {w[2]:.3f}")
    raise SystemExit(0)
if not (args.country and args.scope and args.source):
    raise SystemExit("ERROR: give --country, --scope and --source. Run with --list to see every available combination.")
key = (args.country.strip().title(), args.scope, args.source.strip())
if key not in T:
    raise SystemExit(f"ERROR: no weights for {key}. Run with --list to see the available combinations.")
GIVEN = dict(zip(FE, T[key]))
print(f"weights used  country={key[0]} scope={key[1]} source={key[2]}  ->  dist {GIVEN['m_dist']:.4f} | swappable {GIVEN['swap_batt']:.4f} | waiting {GIVEN['people_wait']:.4f}  (sum {sum(GIVEN.values()):.4f})")

ev = pd.read_csv(f"{C.INTER}/events.csv"); cd = pd.read_csv(f"{C.INTER}/candidates_long.csv").merge(ev[["bms_id", "max_range_km"]], on="bms_id")
cd = cd[(cd.swap_batt >= C.MIN_SWAP_SHOW) & (cd.m_dist <= cd.max_range_km)]
def iqr(s): q1, q3 = s.quantile(.25), s.quantile(.75); i = q3 - q1; return max(q1 - 1.5*i, 0.0), q3 + 1.5*i
fen = {f: iqr(cd[f]) for f in FE}; cl = pd.DataFrame({f: cd[f].clip(*fen[f]) for f in FE})
P = {"features": FE, "given_weight_shares": GIVEN, "weights_source": {"country": key[0], "scope": key[1], "source": key[2], "file": os.path.basename(XLSX)},
     "mean": cl.mean().tolist(), "std": cl.std(ddof=0).tolist(),
     "coef": [SIGN[f] * GIVEN[f] for f in FE], "intercept": 0.0, "fences": fen,
     "formula": "score = 1/(1+exp(-(intercept + sum coef_j*((clip(x_j)-mean_j)/std_j))))"}
os.makedirs(C.OUT, exist_ok=True)
json.dump(P, open(f"{C.OUT}/model_params.json", "w"), indent=2)
print(json.dumps({k: P[k] for k in ("coef", "mean", "std")}, indent=1))

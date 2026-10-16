# STAGE 06 — ROAD distance (OSRM, driving) from each rider's low-SOC point to
#   (a) the station actually used, (b) the station recommended by the LEARNED weights, (c) by the GIVEN weights.
# One OSRM /table call per rider (1 source, up to 3 unique destinations). Public demo server, ~1 req/s. Resumable.
import os, time, requests, pandas as pd
import config as C
HOST, SLEEP = "http://router.project-osrm.org", 1.0
OUTF = f"{C.INTER}/osrm_road_distances.csv"
LEARNED_DIR, GIVEN_DIR = os.path.join(C.OUT_BASE, "learned"), os.path.join(C.OUT_BASE, "given")   # run Route B with RUN_NAME=learned and Route A with RUN_NAME=given first
ev = pd.read_csv(f"{C.INTER}/events.csv").set_index("bms_id")
L = pd.read_csv(f"{LEARNED_DIR}/rider_level_100pct_adoption.csv")[["bms_id", "actual_code", "rec_code"]].rename(columns={"rec_code": "learned_rec_code"})
G = pd.read_csv(f"{GIVEN_DIR}/rider_level_100pct_adoption.csv")[["bms_id", "rec_code"]].rename(columns={"rec_code": "given_rec_code"})
R = L.merge(G, on="bms_id"); m = C.load_master().set_index("station_code")
done = set(pd.read_csv(OUTF).bms_id) if os.path.exists(OUTF) else set()
todo = R[~R.bms_id.isin(done)]; print(f"riders {len(R):,} | already done {len(done):,} | to do {len(todo):,}", flush=True)
cols = ["bms_id", "road_actual_km", "road_learned_rec_km", "road_given_rec_km"]
buf, t0, s = [], time.time(), requests.Session()
def flush():
    global buf
    if buf: pd.DataFrame(buf, columns=cols).to_csv(OUTF, mode="a", header=not os.path.exists(OUTF), index=False); buf = []
for i, r in enumerate(todo.itertuples(), 1):
    codes = [r.actual_code, r.learned_rec_code, r.given_rec_code]; uniq = list(dict.fromkeys(codes))
    src = ev.loc[r.bms_id]; pts = [f"{src.lon:.6f},{src.lat:.6f}"] + [f"{m.loc[c,'station_lon']:.6f},{m.loc[c,'station_lat']:.6f}" for c in uniq]
    url = f"{HOST}/table/v1/driving/{';'.join(pts)}?sources=0&destinations={';'.join(str(k) for k in range(1, len(uniq)+1))}&annotations=distance"
    d = None
    for attempt in range(4):
        try:
            j = s.get(url, timeout=30).json()
            if j.get("code") == "Ok": d = dict(zip(uniq, j["distances"][0])); break
        except Exception: pass
        time.sleep(3 * (attempt + 1))
    km = lambda c: round(d[c] / 1000, 3) if d and d.get(c) is not None else float("nan")
    buf.append((r.bms_id, km(r.actual_code), km(r.learned_rec_code), km(r.given_rec_code)))
    if i % 100 == 0: flush(); print(f"  {i:,}/{len(todo):,}  {time.time()-t0:.0f}s", flush=True)
    time.sleep(SLEEP)
flush(); print("DONE", f"{time.time()-t0:.0f}s", flush=True)

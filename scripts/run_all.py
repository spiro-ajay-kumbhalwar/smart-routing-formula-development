#!/usr/bin/env python3
# ===========================================================================
# run_all.py  —  rebuild the 3-feature score, input -> score.
#
#   python run_all.py        # run what the present inputs allow
#   python run_all.py --all  # require every stage, including 03 (needs telemetry)
#
# Stage 03 reads inputs/telemetry_full_day_UG.csv, which is not in the repo
# (862 MB, over GitHub's 100 MB limit). Without it, 03 is skipped and the
# pipeline starts from the shipped intermediate/candidates_with_wait_p95_90.csv,
# which is exactly what 03 would have produced. 04-05 then reproduce the score.
#
# Stops immediately if any stage fails (non-zero exit).
# ===========================================================================
import os, sys, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TELEMETRY = os.path.join(ROOT, "inputs", "telemetry_full_day_UG.csv")
WAITS     = os.path.join(ROOT, "intermediate", "candidates_with_wait_p95_90.csv")

STAGES = [
    ("03_waiting_counts.py",   "people-waiting per candidate (p95=49, 90-min lookback)"),
    ("04_enrich_and_ideal.py", "3-feature cost -> ideal station (+ storage flags baked in)"),
    ("05_learn_formula.py",    "learn the deployable 3-feature formula -> THE SCORE"),
]


def run(script, desc):
    print(f"\n{'='*72}\n>>> {script}  —  {desc}\n{'='*72}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, script], cwd=HERE)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"\n!!! FAILED: {script} (exit {r.returncode}) after {dt:.0f}s — STOPPING.", flush=True)
        sys.exit(r.returncode)
    print(f"--- done {script} in {dt:.0f}s", flush=True)
    return dt


def main():
    require_all = "--all" in sys.argv
    stages = list(STAGES)

    if not os.path.exists(TELEMETRY):
        if require_all:
            print(f"!!! --all needs {TELEMETRY}, which is missing. See README.")
            sys.exit(1)
        if not os.path.exists(WAITS):
            print(f"!!! Neither telemetry nor {WAITS} is present — cannot start.")
            sys.exit(1)
        stages = stages[1:]
        print("NOTE: telemetry absent -> skipping 03; starting from the shipped\n"
              "      intermediate/candidates_with_wait_p95_90.csv (03's own output).")

    print(f"3-FEATURE SCORE REBUILD — {len(stages)} stage(s)")
    t0 = time.perf_counter(); times = {}
    for script, desc in stages:
        times[script] = run(script, desc)
    total = time.perf_counter() - t0
    print(f"\n{'='*72}\nALL DONE in {total:.0f}s\n{'='*72}")
    for s, dt in times.items():
        print(f"  {dt:6.0f}s  {s}")
    print("\nScore -> outputs/station_scores_top10.csv, outputs/formula_3feature.xlsx")


if __name__ == "__main__":
    main()

# Pipeline Notes — MUST-NOT-SKIP rules for rebuilding the enriched file

These are the non-obvious rules baked into the pipeline. **If you regenerate the
enriched file, every one of these must still be applied** — they are easy to
lose in a rebuild and each one materially changes the result.

---

## 1. ⭐ STORAGE FILTER (the one most easily missed)

**Rule:** a candidate swap station whose **swappable count at that moment is
≥ 5 × its `max working batteries`** (from `station_capacity_utilisation.xlsx`,
the Deficit file) is acting as a **battery warehouse, not a swap point**, and
**must be dropped from consideration**.

- Example: **Jumia Warehouse** has `max working batteries = 13` → threshold
  **5 × 13 = 65**. Whenever its swappable count exceeds 65 it is dropped.
  It exceeds 65 in **94%** of the times it appears as a candidate.
- It is a **per-moment** check: below the threshold the same station is treated
  as a normal swap station.
- Implemented in `config.is_storage(name, swap)`; applied inside `candidates()`
  in **stage 04** (ideal pick + verdict) and **stage 05** (formula + scores).

**Why it must never be skipped:** without it the model funnels ~3,160 riders to
one warehouse, the learned `swap_batt` weight balloons from 6% to 43%, and
top-1 accuracy collapses. With it, load spreads and accuracy is 82%.

**How the enriched file now records it (so it can't be lost):**
- every station cell carries a flag: `{name: {swap, wait, storage}}`
  (`storage = 1` means dropped as a warehouse at that moment);
- two columns per event: `n_storage_dropped`, `storage_dropped_stations`.

If a rebuild produces an enriched file **without** the `storage` flag or those
two columns, the filter was skipped — stop and re-apply it.

## 2. TIME ZONE — everything is UTC

All timestamps (telemetry, swaps, events) are **UTC**; Uganda is **UTC+3, no
DST**. So **6–8pm local = UTC 15:00–17:00**. Any hour-based reporting slice must
convert local→UTC first. The wait model itself is timezone-neutral (it compares
time-differences within one clock), so only reporting windows need care.

## 3. CANDIDATE RADIUS — max range, not a 10 km cap

Candidates are built out to the SoC-based **max range**
(`0.9997·SoC − 1.582`, up to 18.41 km at 20%), with a tighter **safe radius**
(0.5→0.7 × max range, 12.89 km at 20%) inside it. The columns are *named*
`stations_within_10km*` for legacy reasons — that name is misleading; it is
**not** a 10 km cap.

## 4. WAITING = p95 SOC (49) + 90-min lookback + 6 filters

A battery counts toward a station's queue only if it: SoC ≤ **49**, within
100 m, **arrived from >300 m**, arrived within **90 min**, pinged in the last
**3 min**, charge **not rising** (>3% ⇒ charging), and **not already swapped**;
the querying rider's own battery is excluded. (See `config.py` constants and
`03_waiting_counts.py`.) Verified: every stored `wait` value is an exact,
condition-satisfying count (`verify_waits.py`, 100% match).

## 5. UTILISATION IS NOT A FEATURE

The capacity file is used ONLY for: the storage filter (rule 1), the
capacity-aware caps (stage 07), and outcome reporting. It never enters the
score. Dropping it is deliberate.

## 6. OSRM GEOMETRY IS CACHED

Road/travel distances (`intermediate/*_cached.csv`) are reused, not re-fetched
(a fresh fetch is ~2h for an identical result). They are treatment-independent.

---

**Rebuild order:** `00 → (cached 01–02) → 03 → 04 → 05 → 06 → 07`.
After `04`, sanity-check: the enriched file has `storage` flags in its cells and
the `n_storage_dropped` column. If not, rule 1 was skipped.

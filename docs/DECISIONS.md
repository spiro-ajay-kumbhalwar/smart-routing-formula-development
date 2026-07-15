# The 3-Feature Smart-Routing Model — Every Decision, Explained

**Goal:** when a rider's battery runs low, recommend the *best* swap station using **three features only — distance, swappable batteries, and people waiting** (no utilisation). This document justifies every choice with the data behind it.

---

## The final formula

We recommend the reachable station with the **highest score**:

```
z_j   = (x_j − mean_j) / std_j                    (standardize each feature)
s     = b0 + b1·z(distance) + b2·z(swappable) + b3·z(waiting)
score = 1 / (1 + e^(−s))                          (probability, 0–1)
```

Learned coefficients (fresh, on this model's data):

| feature (x) | mean | std | coef (β) | importance |
|---|---:|---:|---:|---:|
| distance, km | 9.86 | 4.43 | **−2.06** | **63.9%** |
| swappable batteries | 4.45 | 3.16 | **+0.20** | 6.3% |
| people waiting | 1.22 | 1.37 | **−0.96** | **29.8%** |
| intercept (b0) | | | −2.21 | |

**Reads as:** closer is better (−), more stock is better (+), shorter queue is better (−). **Distance dominates; the queue is the clear second factor.** Accuracy: it reproduces the ideal choice **81.9%** of the time (top-1), vs 64% for a naive "always nearest" rule.

> ⚠️ **These numbers are *learned outputs*, not fixed constants.** They are re-fit every time the model runs. If the waiting model or data changes, they change — always present the freshly-generated numbers, never a hard-coded copy.

---

## Decision 1 — Trigger the recommendation at SoC ≤ 20%
**Why:** 20% is the operational "low battery" point where a rider must plan a swap. We detect each battery's first dip to ≤20% and route from there. It is the standard alarm threshold, early enough to still have range to reach a good station.

## Decision 2 — Count a battery as a *swap arrival* at SoC ≤ 49% ("p95 SOC")
**Why 49 and not 30:** we measured the SoC at which riders **actually** swap, across **21,619 real swaps**:

| p50 | p75 | p90 | **p95** | p99 |
|---|---|---|---|---|
| 21% | 33% | 44% | **49%** | 59% |

**97% of real swaps happen at ≤49%.** So a battery sitting at ≤49% near a station is almost certainly a rider who came to swap. The old cutoff of 30% caught only **71%**, missing a quarter of genuine swap-arrivals and under-counting queues. **49% = the 95th percentile of real swap behaviour.** See the plotted distribution in **`outputs/soc_p95_distribution.png`** (navy = SoC ≤ 49; cumulative curve reaches 97% at 49).

## Decision 3 — Count someone as "waiting" if they arrived in the last 90 minutes
**Why 90:** the median time from hitting 20% to actually swapping is ~65 min, so 90 min comfortably spans a typical in-progress trip without dragging in stale arrivals. We also tested 60 / 90 / 120-minute windows — **all three give the same station ranking**; 90 is the balanced middle operating point. (Longer windows only inflate the "before" baseline; they don't change *who* is busiest.)

## Decision 4 — What makes a battery genuinely "waiting"
A battery counts toward a station's queue only if **all** hold — each filter removes a specific false positive:

| Filter | Removes |
|---|---|
| SoC ≤ 49 | fully-charged rack inventory |
| within 100 m | bikes passing nearby |
| arrived from >300 m away | bikes permanently parked there |
| pinged in the last 3 min | riders who already left |
| **charge not rising** (>3% above arrival) | **batteries charging on the rack** |
| not already in the swap log | riders who already swapped |

Without these, a warehouse of charging batteries reads as a 90-person "queue." With them, we count real riders. (This is why an earlier crude count showed ~14 at a station where only ~6 were truly waiting.)

## Decision 5 — How far a low rider can reach (the safety radius)
**Max range** a battery can travel: `max_range_km = 0.9997 × SoC − 1.582` (supplied by engineering). We **validated** it against observed travel: **94.3%** of real post-trigger trips fall within it — a sound upper bound. At 20% that's **18.4 km**.

**Safety radius** = a fraction of max range, tighter when low: **0.50 at 0% → 0.70 at ≥20%** charge. Reason: a drain at low charge = a *stranded* rider, so we don't send them to the very edge. At 20% the safe radius is **12.9 km**. A station past the safe radius but within max range is flagged "at risk," not excluded.

### How the safety distance is used
Safety distance is the **preference boundary** — it decides which stations are "comfortable" reaches vs "cutting it close." It is used in `pick_ideal` (stage 04) to split candidates into two pools before choosing:

- **max range** = `0.9997·s − 1.582` (the absolute farthest they can get)
- **safety distance** = `safety_factor(s) × max range`, `safety_factor` = 0.5 (at 0%) → 0.7 (at ≥20%)

At 20% that's a **safe zone of 0–12.89 km** and an **"at-risk" zone of 12.89–18.41 km**.

```python
radius = reachable_km(soc)          # safety distance
rng    = MAX_RANGE(soc)             # max range
safe = [c for c in cands if dist <= radius]   # comfortable
feas = [c for c in cands if dist <= rng]      # reachable but maybe tight
```

**The tier ladder** — the model walks down this and takes the first non-empty tier, choosing lowest-cost within it:

| # | Tier | Condition | Uses |
|---|---|---|---|
| 1 | `guaranteed_swap` | a battery will be left after the queue **AND within safety distance** | **safe** |
| 2 | `guaranteed_swap_at_risk` | guaranteed, but only within max range | at-risk |
| 3 | `best_effort_stocked` | has stock **AND within safety distance** | **safe** |
| 4 | `best_effort_stocked_at_risk` | has stock, only within max range | at-risk |
| 5 | `reachable_no_stock` | in range, no stock | — |
| 6 | `strand_risk_nearest` | nothing reachable | — |

So a station **inside the safety distance always wins over an equally-good one beyond it**. The rider is only sent into the "at-risk" zone (between safe radius and max range) when there is no acceptable option within the safe zone — and when that happens, the pick is labelled `..._at_risk` so it is visible.

**Why:** a drain at low charge = a stranded rider. The safety distance keeps the model from routing someone to the very edge of their range unless it has no choice, and the margin is tighter when the battery is lower (0.5× at empty, 0.7× when healthier) — exactly when stranding is most costly. It also surfaces in `station_scores_top10.csv` via a `within_safe_radius` flag per suggested station.

**In short:** max range decides what is *reachable*; safety distance decides what is *comfortable*, and the model prefers comfortable over tight every time.

## Decision 6 — Drop "storage" stations (the warehouse filter)
**Why:** a handful of locations hold hundreds of batteries — they're **battery stores, not swap points**. If a candidate's stock at that moment is **≥ 5× its `max working batteries`**, we drop it. Example: **Jumia Warehouse** has 13 max working batteries → dropped whenever its stock exceeds **65** (which is 94% of the time). **This is essential:** without it, the model funnels *everyone* to one high-stock warehouse (3,160 riders to a single site) and the formula gets distorted (swappable-battery weight ballooned to 43%). With it, recommendations spread realistically and accuracy jumps to 82%. Uses station capacity only — **not a scoring feature**.

*Recorded in the enriched file so it is never lost on a rebuild:* every candidate cell carries a `storage` flag (`{name: {swap, wait, storage}}`) and each event has `n_storage_dropped` / `storage_dropped_stations` columns. See **[PIPELINE_NOTES.md](PIPELINE_NOTES.md)** for the must-not-skip rebuild rules.

## Decision 7 — The interpretable cost rule (how we label the "ideal" station)
Before learning weights, we label each event's ideal station with a transparent **minutes-of-hassle** cost (lower = better):

```
cost = 3·distance(km)  +  3·people_waiting  −  0.5·spare_batteries  +  5 (if only 1 battery left)
```
- **3 min/km** — riding at ~20 km/h is ~3 min per km
- **3 min/person** — ~3 min to serve each person ahead in the queue
- **−0.5 per spare battery** — a small buffer bonus (tie-breaker)
- **+5 for a last battery** — one battery left is a risky bet; penalise but still allow it

Then the model **learns** how riders actually weigh these three features (the formula above), using the cost rule's picks as the target.

## Decision 8 — Why utilisation is dropped
Three data-backed reasons:
1. **Its signal collapses** — capping utilisation at 100% flattens 135 stations, and its learned weight fell to ~0.
2. **Poor coverage** — utilisation is missing for 964 stations; we'd be imputing more than we measure.
3. **It performs best without it** — the 3-feature model matches rider choices as well as the 4-feature one, and is simpler to explain and deploy.

---

## How it benefits — if 80% of riders follow the recommendation

| Metric | Before | After | Change |
|---|---:|---:|---:|
| **Avg people waiting per rider** | 1.09 | **0.53** | **−51%** |
| **% riders facing a queue** | 49% | **33%** | −16 pts |
| **Total person-waits** | 6,739 | **3,300** | **−3,439** |
| Max riders sent to one station | 138 | 130 | no overload |

**Roughly half the waiting disappears.** And the plan is **capacity-feasible**: in the capacity-aware simulation (which caps each station at its real daily capacity and redirects overflow), **no station overflowed** — zero riders had to be redirected. The recommendation spreads load without exceeding any station's limit.

---

## A note on time zones (a bug we fixed)
All raw data (telemetry, swaps) is in **UTC**; Uganda is **UTC+3, no DST**. So **"6–8pm local" = UTC 15:00–17:00**. Earlier reporting sliced 18:00–20:00 (= 9–11pm local) — the wrong window. Every reporting step in this folder uses the correct UTC window. The waiting *model itself* is timezone-neutral (it compares time-differences within one clock), so only the reporting slices needed the fix.

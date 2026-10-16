# Smart routing – people-waiting model (peak 16:00–20:00 local)

For every rider whose battery first drops to ≤ 20 % SOC during the peak, the pipeline finds the stations within range, scores
them on **distance, swappable batteries and people waiting**, and recommends one. It then compares that with where the rider
actually swapped, and (optionally) simulates what happens if every rider follows the recommendation.

One run = **one country, one day**. The weights can either be **learned** from your data (Route B) or taken from the
**already-learned** weights sheet (Route A).

```
final_folder/
├── README.md
├── .env.example               <- copy to .env and fill in your AWS credentials (.env is git-ignored)
├── input_files/               <- YOU put the input data here (see "Input files")
├── query_files/               <- the Athena queries that produce those inputs
├── already_learned_weights/   <- Weight_Share_Summary_21_25_Sept_2026.xlsx (used by Route A)
├── scripts/                   <- the pipeline (config.py + stages 01 … 06)
├── intermediate/<country>_<day>/   <- created by the scripts, shared by both routes
└── outputs/<country>_<day>/<RUN_NAME>/   <- created by the scripts, one folder per route (learned | given)
```

Python packages: `pandas numpy scikit-learn xgboost openpyxl pyarrow requests`.

---

## Quick start

All commands are run from `final_folder/scripts/`. Country, day and route are set with environment variables (or edit the
settings block at the top of `config.py`). Defaults: `COUNTRY=Rwanda`, `DAY=2026-09-18`, `RUN_NAME=learned`.

```bash
cd final_folder/scripts
export COUNTRY=Rwanda DAY=2026-09-18          # Windows: set COUNTRY=Rwanda  /  set DAY=2026-09-18

# Step 0 - download the people-waiting snapshots from S3 for the date/time YOU choose (UTC; needs AWS credentials - see below)
python 00_fetch_people_waiting.py --from "2026-09-18 13:00" --to "2026-09-18 18:00"

# Step 1 - shared by both routes (independent of the weights)
python 01_build_choice_set.py                 # events + candidate stations
python 02b_travel_distance.py                 # how far each rider actually travelled to the swap
```

### Route B – learn the weights from the input data  (`RUN_NAME=learned`)

Use this when you want to know **what weights the logistic regression gets for your input data**.

```bash
export RUN_NAME=learned
python 02_learn_weights.py                    # learns the weights  -> learned_weights.csv + model_params.json
python 03_simulate_100pct.py                  # 100 % adoption simulation (see the data caveat before using it)
python enriched.py                   # enriched file: actual vs ideal station per rider
python 07_build_summary.py                    # summary workbook -> summary_learned_weights.xlsx
```

### Route A – use already-learned weights  (`RUN_NAME=given`)

Use this when you do **not** want to learn weights and prefer to apply weights that were already learned. Pick the country, the
scope (`full` = full-day weights, `peak` = peak-hours weights) and the source from
`already_learned_weights/Weight_Share_Summary_21_25_Sept_2026.xlsx`:

```bash
export RUN_NAME=given
python 02_params_from_given_weights.py --list                 # prints every available combination
python 02_params_from_given_weights.py --country Rwanda --scope peak --source avg_21_25
python 03_simulate_100pct.py
python enriched.py
python 07_build_summary.py                                    # summary workbook -> summary_given_weights.xlsx
```

`--source` is one of: `avg_21_25` (5-day average), a single day `2026-09-21` … `2026-09-25`, or – for **Uganda, peak only** –
`uganda_22jun_recalculated` (22 June 2026 weights recomputed with the updated people-waiting logic and available-batteries file;
use this one) or `uganda_22jun_old` (superseded). `--country` defaults to `COUNTRY`.

| Country | Peak-hours average of 21–25 Sept (distance / swappable / waiting) |
|---|---|
| Rwanda | 20.7 % / 32.9 % / 46.3 % |
| Kenya | 48.5 % / 25.5 % / 25.9 % |
| Uganda | 48.3 % / 48.4 % / 3.3 % |
| Uganda 22 June (recalculated) | 56.3 % / 5.6 % / 38.1 % |

Learning on a single day will **not** necessarily reproduce the sheet (Rwanda 18 Sept peak learned about 30 / 20 / 49 against
about 21 / 33 / 46 in the sheet): the two come from different days and set-ups.

### The summary workbook (`07_build_summary.py`)

Run it once per route after script 03. It writes `outputs/<country>_<day>/<RUN_NAME>/summary_learned_weights.xlsx` (Route B) or
`summary_given_weights.xlsx` (Route A), with 11 sheets: waiting before/after (static), distance before/after, the scoring formula,
how "before" is obtained, headline numbers (incl. the dynamic / load-aware figure), queue-length distribution, by local hour, by actual
station, 25 example riders (random sample, fixed seed), all riders, and the station load (riders per station before vs after – the herding check). **The two workbooks are the comparison between the
routes** – put `summary_learned_weights.xlsx` and `summary_given_weights.xlsx` side by side. The numbers come straight from
`rider_level_100pct_adoption.csv`, so the data caveat below applies: do not report them while the active-batteries data is missing.
Validated by rebuilding your existing 18 Sept workbooks (10 sheets each) from their stage-03 outputs: every number matches; the 11th sheet (station load) is new and equals `station_load_before_after.csv` (only the wording of two
population notes differs, because MEGA stations are now included, and 2 pairs of tied rows on sheet 8 sort in a different order).

### What the before / after numbers are – and how to check them

* **"Before" is observed.** It is the number of people waiting at the station the rider actually used, from the S3 snapshot at the time
  of the low-SOC event; the swap log confirms where the rider went.
* **"After" is a simulation – an estimate, not proof.** It is what the waiting would have been if every rider had gone to the recommended
  station. It assumes 100 % of riders follow the recommendation and that the same riders arrive at the same times. The **static** figure
  ignores the crowding that redirected riders cause, so it is a best-case upper bound; the **dynamic / load-aware** figure (the
  headline) adds a simple queue model in which each station drains at its observed swaps per minute. Actual queues after a roll-out,
  rider behaviour and swap times are **not measured**.
* **Everything can be checked rider by rider:**

| Where | What it lets you check |
|---|---|
| `10_All_riders` (summary workbook) = `rider_level_100pct_adoption.csv` (stage 03) | every rider: actual station, recommended station, `before_wait`, `after_wait_static`, `after_wait_dynamic`, actual and recommended distance, `extra_km` (negative = shorter) |
| `9_Example_riders` | 25 riders sampled at random (fixed seed 2, shown in time order) for spot checks: actual vs recommended station, before wait, wait at the recommended station (static / dynamic), moved, extra km |
| `5_Waiting_summary`, `6_Queue_distribution`, `7_By_hour` | the headline numbers, riders per queue-length bucket before vs after (static), and the same by local hour |
| `8_By_actual_station` | where today's ("before") waiting is concentrated – which actual stations contribute most. It covers the **before** side only |
| `11_Station_load` (summary workbook) = `station_load_before_after.csv` (stage 03; also the `Station_load` sheet of `people_waiting_reduction_100pct_adoption.xlsx`) | riders per station before vs after (`riders_actual`, `riders_after`, `net_change_riders`) and the average wait they face – the **herding check**: a station whose riders jump a lot is being flooded. Examples: JABANA-KABUYE II 151 → 224 riders (+73) in the earlier 18 Sept run; in the MEGA-included test with max-working-batteries data, KIMIRONKO MAKITA MEGA-SWAP 585 → 1,316 (+731) – the herding the data caveat describes |

### Compare the two routes on road distance (optional)

Run **both** routes first (same country and day), then:

```bash
python 06_osrm_road_distance.py               # driving distance (OSRM) to: actual station, learned pick, given pick
```

### Step 0 in detail – choosing the date and time, and AWS credentials

**Choose any date / time range** (all times are **UTC**, because the S3 `run_date` / `run_time` are UTC):

```bash
python 00_fetch_people_waiting.py --from "2026-09-18 13:00" --to "2026-09-18 18:00"   # exact window, both ends inclusive
python 00_fetch_people_waiting.py --from "2026-09-17 22:00" --to "2026-09-18 02:00"   # may cross midnight / span several days
python 00_fetch_people_waiting.py --day 2026-09-18                                     # whole day (repeat --day for more days)
python 00_fetch_people_waiting.py                                                      # no option = the whole DAY from config.py
python 00_fetch_people_waiting.py --from "2026-09-18 13:00" --to "2026-09-18 18:00" --dry-run   # only list, download nothing
```
A local time works too if you give the offset, e.g. `"2026-09-18 16:00+02:00"` is converted to 14:00 UTC.

**Which window do I need?** For each low-SOC event at time T the pipeline uses the latest snapshot at or before T. So start the
window a little **before** the peak (30–60 minutes is safe) and end it at the peak end. For Rwanda, peak 16:00–20:00 local =
14:00–18:00 UTC, so `13:00` to `18:00` is enough (20 snapshots instead of 96). Checked on 18 Sept 2026: the events and candidates
built from those 20 snapshots are identical to the ones built from all 96. The script prints a note if your window does not cover the
peak of the `COUNTRY` / `DAY` set in `config.py`. Re-running is safe: complete files are skipped, damaged ones are downloaded again.

**AWS credentials – create a `.env` file** (development):
1. In `final_folder/`, copy `.env.example` to **`.env`**.
2. Fill in `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` (plus `AWS_SESSION_TOKEN` for temporary keys); `AWS_REGION` is `ap-south-1`.
3. `config.py` loads the file automatically (a real environment variable always wins over the file). The values are never printed.
4. **Never commit or share `.env`** – it is listed in `.gitignore`. Never put keys inside a script.

The account needs read access (`s3:ListBucket`, `s3:GetObject`) on `spiro-dataeng-dev-landing`. Without credentials the script stops
with a clear message. An `AWS_PROFILE` from `~/.aws/credentials` also works.

**Moving to production.** A `.env` file with keys is for development only. When this is taken to production, **write a separate
script that picks the credentials from AWS itself** (for example an IAM role attached to the server, or AWS Secrets Manager /
Parameter Store) instead of a `.env` file. **That production script has not been written yet.** The download logic in
`00_fetch_people_waiting.py` can be reused as it is: with no keys set, boto3 picks up an attached IAM role automatically.

---

## Running the scripts: one by one, or all in one go

All commands are run from `final_folder/scripts/`. Settings come from `config.py` or from environment variables
(`COUNTRY`, `DAY`, `RUN_NAME`) – the same values must be used by every script of a run. `config.py` itself is never run; every other
script imports it.

### A. One script at a time (solo)

Each script reads the files written by the ones before it, so keep the order. A script that cannot find what it needs stops and says
which file is missing.

| # | Command | Needs first | Writes |
|---|---|---|---|
| 0 | `python 00_fetch_people_waiting.py --from "2026-09-18 13:00" --to "2026-09-18 18:00"` | AWS credentials in `.env`. **Optional** – skip it if `input_files/people_waiting_at_ss/` is already filled | `input_files/people_waiting_at_ss/…` |
| 1 | `python 01_build_choice_set.py` | all files in `input_files/`, including `active_batteries.csv` | `intermediate/…/events.csv`, `candidates_long.csv` |
| 2b | `python 02b_travel_distance.py` | step 1 | `intermediate/…/travel_distance_per_battery.csv` |
| 2 (B) | `RUN_NAME=learned python 02_learn_weights.py` | step 1 | `outputs/…/learned/learned_weights.csv`, `model_params.json` |
| 2 (A) | `RUN_NAME=given python 02_params_from_given_weights.py --scope peak --source avg_21_25` | step 1 (`--list` shows the choices) | `outputs/…/given/model_params.json` |
| 3 | `RUN_NAME=learned python 03_simulate_100pct.py` (or `given`) | steps 1 and 2 of that route | `rider_level_100pct_adoption.csv`, `people_waiting_reduction_100pct_adoption.csv/.xlsx`, `station_load_before_after.csv` |
| – | `RUN_NAME=learned python enriched.py` (or `given`) | steps 1, 2b and 2 of that route | `enriched.csv` |
| 7 | `RUN_NAME=learned python 07_build_summary.py` (or `given`) | step 3 of that route | `summary_learned_weights.xlsx` / `summary_given_weights.xlsx` |
| 6 | `python 06_osrm_road_distance.py` | steps 1 and 3 of **both** routes; internet access to the OSRM server (about 1 s per rider) | `intermediate/…/osrm_road_distances.csv` |

`RUN_NAME=learned` is the default. `RUN_NAME=… python …` sets the route for that one command; use `export RUN_NAME=given` to set it for
all the following commands of your terminal session. To change country or day: `COUNTRY=Kenya DAY=2026-09-21 python 01_build_choice_set.py`
(set both for **every** script of the run).

### B. Everything in one go

There is no single run-all script yet; chain the commands in a shell instead. With `&&` the chain **stops at the first failing
step**, so nothing later runs on bad input. Both routes:

```bash
cd final_folder/scripts
export COUNTRY=Rwanda DAY=2026-09-18

# optional step 0 - remove these two lines if the people-waiting files are already in input_files/
python 00_fetch_people_waiting.py --from "2026-09-18 13:00" --to "2026-09-18 18:00" && \

# shared
python 01_build_choice_set.py && python 02b_travel_distance.py && \

# Route B - learned weights
RUN_NAME=learned python 02_learn_weights.py && RUN_NAME=learned python 03_simulate_100pct.py && \
RUN_NAME=learned python enriched.py && RUN_NAME=learned python 07_build_summary.py && \

# Route A - already-learned weights (change --scope / --source / country as needed)
RUN_NAME=given python 02_params_from_given_weights.py --scope peak --source avg_21_25 && \
RUN_NAME=given python 03_simulate_100pct.py && RUN_NAME=given python enriched.py && \
RUN_NAME=given python 07_build_summary.py

# optional road-distance comparison (needs both routes finished)
python 06_osrm_road_distance.py
```

* **Only one route?** Delete the other route's lines (and keep a `&& \` at the end of every line except the last).
* The chain above (without steps 0 and 6) was run from a clean state on the 18 Sept 2026 Rwanda data: it finished without errors in about
  2.5 minutes. Step 0 needs your AWS credentials and step 6 an internet connection, so they were not part of that run.
* For bash (Linux, macOS, Git Bash). It has not been tested on Windows cmd / PowerShell, where environment variables are set differently
  (`set RUN_NAME=learned` / `$env:RUN_NAME="learned"`).
* Remember the **data caveat** below: with only max-working-batteries data the simulation (step 3) and the summary workbooks (step 7)
  are not reliable, even though the chain runs.

---

## Input files (`input_files/`)

| File | Needed columns | Time zone |
|---|---|---|
| `pings.csv` | `datetime_utc`, `bms_id`, `battery_soc`, `location_latitude`, `location_longitude` | UTC |
| `swaps.csv` | `Swap Date`, `Country`, `Station`, `Incoming Battery OEM` | UTC |
| `available_batteries.csv` | `interval_start_local`, `level` (rows with `station` are used), `station_name`, `station_id`, `available_batteries_80_plus` | **local** (shifted to UTC by the code) |
| `master_stations.csv` | `station`, `station_lat`, `station_lon`, `station_code`, `country` | – |
| `people_waiting_at_ss/run_date=YYYYMMDD/run_time=HHMM/*.parquet` | `swap_station_id` (holds the station **code**), `people_waiting` | UTC |
| `active_batteries.csv` (or `.xlsx`) | one station column + one battery-count column – see "Warehouse filter" | – |

Where each comes from:

| Input | Source |
|---|---|
| `pings.csv` | `query_files/query_to_extract_battery_pings_data.txt` (Kenya / Uganda / Rwanda sections – change the dates) |
| `swaps.csv` | `query_files/swap_data.txt` (add the date and country filter shown in the comments) |
| `available_batteries.csv` | `query_files/Available_batteries_query.txt` (change the dates) |
| `master_stations.csv` | `query_files/master_station.txt` (set the country, with single quotes: `country = 'Rwanda'`) |
| `people_waiting_at_ss/…` | **`scripts/00_fetch_people_waiting.py`** – downloads the date/time range you choose (`--from` / `--to`, UTC) from S3 bucket `spiro-dataeng-dev-landing`, prefix `data/people_waiting_at_ss/run_date=YYYYMMDD/` (96 snapshots per day, every 15 min) into `input_files/people_waiting_at_ss/` in the layout the pipeline expects. The feed covers several countries; the code keeps only the country's own stations. |
| `active_batteries.csv` | `query_files/query_to_extract_active_&_charged_batteries.txt` |

Time-window notes:
* **Pings** must cover the whole peak. Pings that stop before a rider's swap give a partial travelled distance
  (flagged `pings_end_before_swap`).
* **Swaps** must cover the peak **plus about 3 more hours**: the actual swap is the battery's first swap within 3 h after the
  low-SOC event. Peak 16:00–20:00 local is 14:00–18:00 UTC in Rwanda, so swaps up to 21:00 UTC are needed. Pulling the full UTC
  day is the simplest way.
* UTC offsets used: Rwanda +2, Kenya +3, Uganda +3 (no daylight saving).

---

## Scripts (`scripts/`)

| Script | Route | What it does | Reads | Writes |
|---|---|---|---|---|
| `00_fetch_people_waiting.py` | both | Downloads the people-waiting snapshots of the date/time range you choose (`--from`, `--to`, `--day`, `--dry-run`; UTC) from S3 into `input_files/people_waiting_at_ss/run_date=…/run_time=…/` (same layout as S3). Re-runnable: complete files are skipped, damaged ones redone. Warns if nothing is found or the window does not cover the peak. **Credentials come from a `.env` file, never from the script** – see "Step 0 in detail". | S3 | `input_files/people_waiting_at_ss/…` |
| `config.py` | both | Shared settings and helpers: `COUNTRY` / `DAY` / `RUN_NAME` / `PEAK_LOCAL`, input paths, output folders, model constants, the cost formula, haversine distance, loaders for master / people waiting / available batteries / active batteries. Stops with a clear message if an input is missing. Imported by every script – never run directly. | – | – |
| `01_build_choice_set.py` | both | Finds each battery's **first ping ≤ 20 % SOC** and keeps it if it falls in the peak window. Finds the **actual swap** (battery's first swap within 3 h). Lists the candidate stations within the battery's max range (nearest 90 after warehouses are removed) with distance, swappable batteries (latest 15-min value ≤ event time) and people waiting (latest S3 snapshot ≤ event time). Applies the warehouse filter. | pings, swaps, available batteries, master, people waiting, active batteries | `intermediate/…/events.csv`, `candidates_long.csv` |
| `02_learn_weights.py` | **B** | Learns the weights. Builds an "ideal" station per event with the hand-set cost rule, winsorises (1.5×IQR), standardises, fits a balanced logistic regression (plus XGBoost as a cross-check). Also cross-checks against the stations riders actually chose. Weight share = \|coef\| / Σ\|coef\|. | `events.csv`, `candidates_long.csv` | `learned_weights.csv`, `learned_weights_from_actual_choices.csv`, `model_params.json` (+ `intermediate/…/choice_set_labeled.csv`) |
| `02_params_from_given_weights.py` | **A** | Builds `model_params.json` from weights picked in the Excel (`--country --scope --source`). No learning; only the standardisation (mean / std / fences) comes from your data. | the Excel, `events.csv`, `candidates_long.csv` | `model_params.json` |
| `02b_travel_distance.py` | both | Distance each rider actually travelled from the low-SOC point to the swap: sum of straight-line hops between pings; hops implying > 120 km/h are dropped as GPS glitches. | `events.csv`, pings | `intermediate/…/travel_distance_per_battery.csv` |
| `03_simulate_100pct.py` | both | **100 % adoption simulation.** Riders are processed in time order; each follows the model's rank-1 station, re-scored live with the queue and stock created by earlier redirected riders (fluid queue; each station drains at its observed swaps/min in the peak, floor 0.02). Compares people waiting **before** (at the actual station) with **after** (dynamic = headline, static = optimistic upper bound). | `model_params.json`, `events.csv`, `candidates_long.csv`, swaps, available batteries, master | `rider_level_100pct_adoption.csv`, `people_waiting_reduction_100pct_adoption.csv` / `.xlsx`, `station_load_before_after.csv` |
| `enriched.py` | both | **The enriched file – one row per low-SOC event:** nearby stations as `station_k = {name:{swap, wait}}` (nearest first), the actual swap station (with its rank and its swappable / waiting at the event time), the **rule-based ideal station** (`final_ideal_swap_station`, with `ideal_reason`), the station the scoring formula picks (`scored_rec_*`, uses the weights in `model_params.json`), distance travelled, and the warehouse-filter columns `n_storage_dropped` / `storage_dropped_stations`. | `events.csv`, `candidates_long.csv`, `travel_distance_per_battery.csv`, `model_params.json` | `enriched.csv` |
| `07_build_summary.py` | both | **The summary workbook of one route** (11 sheets, see "The summary workbook"): before/after people waiting and distance, queue distribution, by hour, by station, example riders, all riders, station load (herding check). Detects the route from `model_params.json`. Options `--out-dir`, `--out-file`. | `rider_level_100pct_adoption.csv`, `station_load_before_after.csv`, `model_params.json` | `summary_learned_weights.xlsx` or `summary_given_weights.xlsx` |
| `06_osrm_road_distance.py` | needs both | Driving distance (public OSRM server, about 1 request/second, resumable) from each rider's low-SOC point to the actual station, the learned-weights pick and the given-weights pick. Reads `outputs/…/learned` and `outputs/…/given`. | `events.csv`, both `rider_level_100pct_adoption.csv` | `intermediate/…/osrm_road_distances.csv` |

Step 0 (`00`) is only needed to obtain the people-waiting input; skip it if the folder is already filled.

Order inside a route: `01` → `02b` → `02` (learn **or** given) → `03` → `enriched.py` → `07`. `01` and `02b` do not depend on the weights, so they
are run once and shared.

---

## Conventions used by every script

### Battery ID matching is case-insensitive

The swap log (`Incoming Battery OEM`) and the telemetry pings (`bms_id`) come from different systems, and they do not
always capitalise the same battery ID the same way. For example, the swap log has `A7246Ax1A1RF003728` while the pings
have `A7246AX1A1RF003728`. Both are the same physical battery – only the case of one letter differs. A strict match would
silently drop that battery, so its low-SOC event and its swap would never be linked.

Matching is therefore done on a lower-cased helper key (`bms_key`). Battery IDs are alphanumeric, so lower-casing changes
only letters, never digits.

The original capitalisation is kept in every output column (`bms_id` carries the **pings** spelling). Only the helper
key is lower-cased, and it is never written to an output file.

### Which stations a rider can be offered

* **Only stations of the rider's own country.** A master row is kept only if its `country` column matches `COUNTRY`
  **and** its `station_code` starts with the country prefix (`RW-`, `KE-`, `UG-`). Rows where the two disagree are dropped
  with a printed warning. (Station *names* cannot be used for this: only 8 Rwanda stations have names starting "RW",
  e.g. RWAMAGANA – the code is the reliable marker.) Checked on real data: with a mixed Rwanda + Kenya + Uganda master
  (1,157 stations) the candidates are still exactly the 286 Rwanda stations.
* **MEGA-SWAP stations are normal candidates.** They are not excluded by name. They go through exactly the same
  warehouse rule as every other station (next section).

---

## Warehouse filter – the ACTIVE-BATTERIES input file

**The query changed.** `query_files/query_to_extract_active_&_charged_batteries.txt` returns the **active batteries of
every swap station**. This is an input, so **the file must be added to `input_files/` first** (save the result as
`active_batteries.csv`, or `.xlsx`). Without it `01_build_choice_set.py` stops with a "Missing input file" message
(or set `USE_STORAGE_FILTER = False` in `config.py` to run without the filter – not recommended).

**Rule (applied in script 01, per rider, at the time of the low-SOC event):**
a station is a **warehouse** – not a swap point – and is removed from that rider's candidates when

    swappable batteries at the station (available_80_plus)  >=  5 x its active batteries

MEGA-SWAP stations are not special-cased: they stay whenever they pass the rule. Removed stations are recorded in
`events.csv` / `enriched.csv` (`n_storage_dropped`, `storage_dropped_stations`, e.g. *"NYAKABANDA-BAOBA II (swap 28 >= 5x4)"*).

**The columns are detected, not hard-coded.**
* station column = first match in `ACTIVE_STATION_COLS`
  (`station_code`, `station_id`, `swap_station_id`, `attached_to_details`, `station_name`, `station`) – it may hold station
  codes **or** station names;
* value column = first match in `ACTIVE_VALUE_COLS`
  (`active_batteries`, `max_working_batteries`, `max_batteries`, `charged_batteries`, `active_and_charged_batteries`) –
  so the file may carry max / active / charged batteries, whichever is present (earlier in the list wins if several exist).
* Spaces, underscores and capitals in column names are ignored.
* If a station has several rows, its **largest** value is used. A station missing from the file, or with a value ≤ 0, is
  **kept** (the rule cannot be applied) and counted in the printout
  (`... 251 of 286 Rwanda stations have a usable value (35 kept unfiltered)`).
* If none of the names match, the script stops and prints the columns it found and exactly what to change.

### Where to edit

| What you want to change | Where |
|---|---|
| Your file uses other column names | `scripts/config.py` → block **`>>> EDIT HERE (1 of 2)`** → add the names to `ACTIVE_STATION_COLS` / `ACTIVE_VALUE_COLS` |
| The multiplier (5×) or switch the filter off | same block → `STORAGE_MULT`, `USE_STORAGE_FILTER` |
| How the rule is applied (e.g. compare with the day's maximum instead of the value at the event time) | `scripts/01_build_choice_set.py` → block **`>>> EDIT HERE (2 of 2)`** |
| Country, day, route name, peak hours | `scripts/config.py` → settings block at the top (or env vars `COUNTRY`, `DAY`, `RUN_NAME`) |

### Data caveat – active batteries vs max working batteries

The rule is built for **active batteries** (what a station normally works with). If the only data available is **max
working batteries** (a capacity figure, e.g. `station_capacity_utilisation.xlsx` from the 22 June deficit analysis), the
5× limit is far too loose and the rule removes almost nothing. **In that case do not use or report the output of
`03_simulate_100pct.py`** (the 100% adoption simulation).

Example – Rwanda, 18 Sept 2026, 16:00–20:00 local, using max working batteries:

| Station | Swappable (avg / max) | Max working | 5× limit | Result |
|---|---|---|---|---|
| NYAKABANDA-BAOBA II | 25 / 30 | 4 | 20 | **Dropped** (small station, oversized stock) |
| GASANZE 2-IIDEPHONSE | 58 / 83 | 43 | 215 | Kept |
| GIKONDO MEGA-SWAP | 44 / 58 | 556 | 2,780 | Kept – can never be dropped |
| NYAMIRAMBO MEGA-SWAP | 145 / 166 | 358 | 1,790 | Kept – can never be dropped |

For a MEGA station the limit is thousands of batteries while the real stock is 44–166, so the rule cannot catch anything.
Across all 286 stations only 2 were dropped (NYAKABANDA-BAOBA II, GAKENKE-MUGUNGA RUTABO). The test file also covers only
251 of 286 stations and only 2 of the 9 MEGAs.

With **active batteries** the same rule would separate stations properly (illustrative numbers, not real data):

| Station | Swappable | Active batteries | 5× limit | Result |
|---|---|---|---|---|
| A real swap point | 30 | 20 | 100 | Kept |
| A warehouse | 40 | 6 | 30 | **Dropped** |
| A MEGA that is really storage | 170 | 25 | 125 | **Dropped** |
| A MEGA that really serves riders | 170 | 80 | 400 | Kept |

**Why the simulation goes wrong without it:** with the filter inactive for MEGAs, the model sees 145 swappable batteries at
NYAMIRAMBO MEGA – the most of any station – and ranks it first. In the test, 45% of riders were sent to a MEGA station, all
joined the same queue, and the simulated waiting got worse. That outcome comes from the missing data, not from the model.

**What still works with max working batteries:** scripts 01, 02b and `enriched.py` (events, candidates, enriched file with actual and
ideal stations). **Before using any simulation result:** add the real active-batteries file to `input_files/` and rerun.

---

## Assumptions and limits

* **One country and one day per run.** Several days = several runs (change `DAY`).
* **Peak window is 16:00–20:00 local** for every country (`PEAK_LOCAL` in `config.py`).
* **The max-range formula** (`0.9997 × SOC − 1.582` km) and the other constants in `config.py` are the same for every country; they
  have not been checked for Kenya or Uganda.
* **Event definition:** a battery's *first* ping ≤ 20 % SOC (over the whole ping file) – a battery that first dropped below 20 %
  before the peak is not an event, even if still low during it.
* **Actual swap:** the battery's first swap within 3 h after the event.
* **Distances are straight-line (haversine)** everywhere except `06_osrm_road_distance.py`.
* **Swap-log time stamps are UTC.**
* **Tested end to end on Rwanda 18 Sept 2026 only.** Kenya and Uganda need their own input files and have not been run here.
* The number of people waiting comes from the S3 feed (latest 15-min snapshot at or before the event); a station absent from a
  snapshot counts as 0.

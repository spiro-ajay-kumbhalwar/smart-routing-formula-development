# Smart-Routing Score Model — input → score

The scoring path only. Given a rider whose battery is low, this recommends the
best battery-swap station from **three features — distance, swappable batteries,
people waiting** (no utilisation).

Extracted from the full `final_3feature_model` pipeline: everything here is on
the path from raw input to the score. The benefit simulation, capacity plan,
hotspot reporting, and proof scripts are not included.

The score:

```
z_j   = (x_j - mu_j) / sigma_j                    for each of the 3 features
s     = b0 + b1*z(distance) + b2*z(swappable) + b3*z(people_waiting)
score = 1 / (1 + e^(-s))         -> recommend the reachable candidate scoring highest
```

Fitted coefficients ship in `outputs/model_params.json`; the presentation sheet
is `outputs/formula_3feature.xlsx`.

---

## Layout

```
score_model/
├── scripts/
│   ├── config.py                 paths, constants, cost function, storage filter
│   ├── 03_waiting_counts.py      -> people_waiting per candidate at time T
│   ├── 04_enrich_and_ideal.py    -> 3-feature cost picks the ideal station (the label)
│   ├── 05_learn_formula.py       -> learns the formula (THE SCORE)
│   └── run_all.py                runs the stages in order
├── inputs/
│   ├── swap_data.csv                     actual swaps (Uganda filtered)
│   ├── master_station_table.csv          station name / code / lat / lon
│   └── station_capacity_utilisation.xlsx capacity — NOT a feature; storage filter only
├── intermediate/
│   ├── candidates_geometry_cached.csv    candidate set + OSRM road distances
│   ├── travel_distance_cached.csv        travel distances
│   └── candidates_with_wait_p95_90.csv   stage 03's output (shipped — see below)
├── outputs/
│   ├── enriched.csv              per-event candidates + ideal pick
│   ├── formula_3feature.xlsx     THE FORMULA
│   ├── model_params.json         deployable coefficients (mu, sigma, beta, b0)
│   ├── learned_weights.csv       weight shares (LR vs XGBoost)
│   ├── station_scores_top10.csv  ranked recommendations per rider
│   ├── ideal_labels.csv, model_validation.csv, outliers_summary.csv, weights_bar.png
└── docs/
    ├── DECISIONS.md              WHY every constant & choice
    └── PIPELINE_NOTES.md         MUST-NOT-SKIP rebuild rules (storage filter etc.)
```

## Telemetry is not in this repo

`inputs/telemetry_full_day_UG.csv` (862 MB of battery pings) exceeds GitHub's
100 MB file limit, so it is gitignored and absent here.

This does not block reproduction of the score. Only `03_waiting_counts.py` reads
telemetry, and its output is shipped as `intermediate/candidates_with_wait_p95_90.csv`.
Stages 04 → 05 rebuild the score from that file and reproduce the shipped outputs.

To rerun stage 03 from raw pings, copy the telemetry CSV into `inputs/` and run
`python run_all.py --all`.

## Run

```bash
pip install -r requirements.txt
cd scripts
python run_all.py          # skips 03 if telemetry absent; runs 04 -> 05  (~1.5 min)
python run_all.py --all    # requires telemetry; runs 03 -> 04 -> 05     (~3 min)
```

Deterministic — same inputs give the same numbers.

## Stages

| Stage | Does | Key output |
|---|---|---|
| 03 | count genuine people waiting at each candidate (SOC ≤ 49, 90-min lookback) | `candidates_with_wait_p95_90.csv` |
| 04 | pick the ideal station by 3-feature cost; drop storage/warehouse stations | `enriched.csv` |
| 05 | learn the deployable formula (logistic regression, XGBoost cross-check) | `formula_3feature.xlsx`, `station_scores_top10.csv` |

Stage 04 produces the rule-based **ideal** label; stage 05 learns the weights
that reproduce those choices as a deployable score. `docs/DECISIONS.md` justifies
every constant.

## Two rules that must not be lost

- **The storage filter is mandatory** (`config.is_storage`). A candidate holding
  ≥ 5× its "max working batteries" is a warehouse, not a swap point, and is
  dropped. Without it the model funnels every rider to one warehouse. See
  `docs/PIPELINE_NOTES.md`.
- **Utilisation is genuinely absent** from scoring. The capacity file is read
  only by the storage filter.

## Time zones

All timestamps in every input are UTC. Uganda is UTC+3 with no DST, so
6–8pm local = **UTC 15:00–17:00**.

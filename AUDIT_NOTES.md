# Code Audit — NYC Taxi Fare Prediction Engine

Requested review: check the logic end-to-end, and specifically evaluate
whether a routing API (e.g. Google Maps) should replace the Haversine
distance calculation. Findings below, most important first.

## 1. Target leakage in the feature set (the real issue)

The original `FEATURES` list included `trip_distance` (the taxi meter's
recorded distance) and `detour_ratio` (`trip_distance / haversine_distance`)
directly as model inputs. Pulling the trained model's feature importances
confirmed the problem:

| Feature | Importance |
|---|---|
| `trip_distance` (metered) | **93.5%** |
| `trip_duration_minutes` | 5.7% |
| `haversine_distance` | 0.16% |
| `detour_ratio` | 0.08% |
| everything else (pickup zone, hour, day, etc.) | <0.5% combined |

NYC yellow-cab fares are calculated by the meter almost directly from
metered distance and time. A model that gets to see `trip_distance` isn't
predicting the fare from trip conditions — it's reconstructing the meter's
own pricing arithmetic, which is a much less interesting (and less honest)
result than "R² = 0.977" makes it sound. Both leaky columns are also only
known *after* a trip ends, so a model trained on them can't actually be used
to quote a fare in advance — which was the whole premise of the project.

**Fix:** `trip_distance` and `detour_ratio` stay in the pipeline for what
they were legitimately useful for — the detour-ratio check that caught
corrupted trips (ratios up into the millions) during data cleaning — but are
dropped from `FEATURES`. The model is retrained on only pre-trip-knowable
inputs: `haversine_distance`, trip time features, passenger count, and the
pickup-zone cluster. Expect R² to drop noticeably and RMSE to rise — that's
the model no longer cheating, not a regression. **I don't have access to the
`yellow_tripdata_2015-01.csv` file this notebook runs on, so I can't compute
the corrected numbers myself — run the updated notebook in Colab (same
place the original ran) and send me the new R²/RMSE/top features so I can
put verified numbers on the resume instead of the old, leaky ones.**

## 2. `is_weekend` bug

```python
# before (bug): only flags Sunday
df_clean['is_weekend'] = df_clean['pickup_dayofweek'].apply(lambda x: 1 if x > 5 else 0)
```

`pandas.dt.dayofweek` is Monday=0 … Sunday=6, so Saturday is `5`. `x > 5` is
only `True` for `6` (Sunday) — Saturday was silently never counted as a
weekend anywhere the feature was used. Fixed to `x >= 5`. Verified against
all seven values (0–6) that the fix flags 5 and 6, the original only flagged
6.

## 3. Missing `passenger_count` validity filter

`df.describe()` showed `passenger_count` has a minimum of **0** in the raw
data — an impossible trip — and no cleaning step filtered it out. It was
flowing straight into the model as a categorical feature value. Added
`passenger_count > 0` to the cleaning filters.

## 4. `SettingWithCopyWarning` / missing `.copy()`

`df_clean = df[valid_finance_distance & ...]` returns a pandas object with
ambiguous view/copy semantics; the next cell then assigns a new column onto
it directly (`df_clean["trip_duration_minutes"] = ...`), which is exactly
what triggered the `SettingWithCopyWarning` visible in the original
notebook's output. It happened to work, but isn't guaranteed to and is a
well-known pandas footgun. Fixed with an explicit `.copy()` on the filter
line.

## 5. Stale hardcoded print statement

```python
print(f"The rows removed for filtering the data as per proper durations are: {111321-110969} rows")
```

Hardcoded numbers left over from an earlier interactive run — correct by
coincidence in the original notebook, but silently went stale the moment an
upstream cleaning step changed (exactly what happened once the
`passenger_count` filter above was added: the row counts shift, and a
hardcoded print doesn't). Replaced with a value computed from the actual
before/after row counts.

## 6. Duplicate evaluation cell

The notebook had two back-to-back cells that re-ran the identical
prediction + RMSE/R² computation and printed the same thing twice — leftover
from iterating in Colab. Removed the duplicate.

## On the Google Maps API question specifically

Evaluated using a routing API (Google Maps Distance Matrix, or the free,
self-hostable OSRM) instead of Haversine for the distance feature. Verdict:
**Haversine is the right choice for this notebook, a routing API would be
the wrong one — but not because the idea is bad.**

- This notebook processes **1.1M+ historical rows in one batch**. Haversine
  is a closed-form formula — free, instant, and vectorizable across the
  whole dataset in one `.apply()`. A routing API would mean 1.1M+ rate-limited,
  billed network calls for a one-time historical analysis. That's not a
  reasonable engineering trade for the accuracy gained (straight-line vs.
  road-network distance correlate closely in a dense grid city like
  Manhattan, which is most of this dataset).
- Where a routing API genuinely earns its cost: **quoting a single live fare
  on demand** — one call, real-time, where actual road distance and current
  traffic matter and the cost/latency of one API call is trivial. That's a
  different feature (a "get an instant fare estimate" tool) built on top of
  this model, not a replacement for how this notebook computes distance
  for a historical batch.

This is genuinely a good question to have raised, and it's a good story for
an interview: knowing *when not* to reach for an API is as much a signal of
engineering judgment as knowing how to call one.

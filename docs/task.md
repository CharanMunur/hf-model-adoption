# Task Instructions — HF Hub Model Adoption Trajectory Project

## Context
Working directory: `~/Documents/idp` (Ubuntu, 8GB RAM, Python venv already activated).
We already have `hub-stats/models.parquet` (2,984,779 rows, full Hugging Face Hub model
metadata, ~1.4GB) downloaded locally.

Full project background is in `project-context.md` (read this first if anything below is unclear).

## Goal of this task
Produce a clean, labeled dataset ready for feature engineering and model training.
Do NOT start feature engineering or model training yet — stop after Step 4 and report back.

---

## Step 1 — Save the filtered subset

Filter `hub-stats/models.parquet` down to:
- `pipeline_tag = 'text-generation'`
- `createdAt >= '2025-01-01' AND createdAt < '2025-07-01'`
- `downloads >= 10`

Use DuckDB (do not load the full file into pandas directly — it's too large for 8GB RAM).

```python
import duckdb

df = duckdb.sql("""
    SELECT *
    FROM 'hub-stats/models.parquet'
    WHERE pipeline_tag = 'text-generation'
      AND createdAt >= '2025-01-01'
      AND createdAt < '2025-07-01'
      AND downloads >= 10
""").df()

print(df.shape)  # expect approx (28276, 20)
df.to_parquet("hub-stats/filtered_subset.parquet", index=False)
```

Confirm the row count is close to 28,276. If it's significantly different, stop and report —
don't proceed, the source file may have changed or the query may be wrong.

## Step 2 — Investigate the weekly snapshot dataset structure

We need historical (multi-date) download data to build a growth label, since
`models.parquet` only has a single point-in-time `downloads` value.

Dataset: `hfmlsoc/hub_weekly_snapshots` on Hugging Face.

```python
from huggingface_hub import HfApi

api = HfApi()
files = api.list_repo_files("hfmlsoc/hub_weekly_snapshots", repo_type="dataset")
print(files)
```

Identify the actual filenames/structure (likely multiple parquet files, one per week, or
a single partitioned file with a date column). Download ONE sample file first and inspect
its columns before pulling everything:

```python
import pandas as pd
sample = pd.read_parquet("hf://datasets/hfmlsoc/hub_weekly_snapshots/<one_file_path>")
print(sample.shape)
print(sample.columns.tolist())
print(sample.head(5))
```

Report back: what columns exist, what the date/snapshot field is called, whether it has
an `id` or `modelId` column that matches the `id` column in our filtered subset, and how
many distinct snapshot dates are available.

## Step 3 — Join filtered subset against weekly snapshots

Once the structure is understood, pull only the snapshot rows relevant to our 28,276
model IDs (don't load the entire weekly snapshot history — filter by matching `id` first).

For each model in our filtered subset, extract:
- `downloads` at the snapshot closest to `createdAt + 30 days` → call this `downloads_day30`
- `downloads` at the snapshot closest to `createdAt + 90 days` (or the latest available
  snapshot if 90 days isn't covered yet) → call this `downloads_day90`

Join these two values back onto the filtered subset by `id`.

Report: how many of the 28,276 models successfully got both `downloads_day30` and
`downloads_day90` values (i.e., how much data loss happened in this join — this matters,
report it honestly even if it's a lot).

## Step 4 — Build the trajectory label

Using `downloads_day30` and `downloads_day90`, compute a growth ratio:
`growth_ratio = (downloads_day90 - downloads_day30) / downloads_day30`

Bucket into three classes:
- `growing` — growth_ratio above some threshold (start with +20%, we may tune this)
- `declining` — growth_ratio below some threshold (start with -20%)
- `stable` — everything in between

Print the class distribution (`value_counts()`normalize=True`) — report this back, since
class imbalance here will affect model choice later.

Save the final labeled dataset:
```python
df.to_parquet("hub-stats/labeled_subset.parquet", index=False)
```

## STOP HERE

Report back:
1. Final row count after the join (Step 3 data loss)
2. Class distribution of the trajectory label (Step 4)
3. Any errors, missing data patterns, or structural surprises encountered
4. The exact column names/structure of `hfmlsoc/hub_weekly_snapshots` (from Step 2)

Do not proceed to feature engineering or model training until this is reviewed.
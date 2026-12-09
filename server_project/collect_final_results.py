from pathlib import Path
import json
import pandas as pd
import numpy as np
from datetime import datetime

ROOT = Path("experiments/accuracy_upgrade/results/final_locked")
OUT = ROOT / "final_results_for_review.txt"

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 500)
pd.set_option("display.max_rows", 1000)
pd.set_option("display.max_colwidth", 200)

lines = []

def add(text=""):
    lines.append(str(text))

def section(title):
    add()
    add("=" * 140)
    add(title)
    add("=" * 140)

def dump_json(name):
    p = ROOT / name
    section(name)

    if not p.exists():
        add("FILE NOT FOUND")
        return

    with p.open(encoding="utf-8") as f:
        obj = json.load(f)

    add(json.dumps(obj, indent=2, ensure_ascii=False))

def dump_csv(name, full=True, head=None):
    p = ROOT / name
    section(name)

    if not p.exists():
        add("FILE NOT FOUND")
        return None

    df = pd.read_csv(p)

    add(f"shape = {df.shape}")
    add("columns =")
    for c in df.columns:
        add(f"  - {c}")

    add()

    if full:
        add(df.to_string(index=False))
    elif head is not None:
        add(df.head(head).to_string(index=False))

    return df


section("FINAL EXPERIMENT REVIEW PACKAGE")
add(f"generated_at = {datetime.now().isoformat()}")
add(f"root = {ROOT.resolve()}")


# ------------------------------------------------------------------
# 1. Completion / provenance
# ------------------------------------------------------------------
dump_json("final_run_started.json")
dump_json("final_run_completed.json")


# ------------------------------------------------------------------
# 2. Small final result tables
# ------------------------------------------------------------------
rate = dump_csv("rate_robustness.csv", full=True)
perfloc = dump_csv("perfloc_summary.csv", full=True)
efficiency = dump_csv("efficiency.csv", full=True)
terminal = dump_csv("advio_terminal_detail.csv", full=True)


# ------------------------------------------------------------------
# 3. Fusion
# ------------------------------------------------------------------
fusion = dump_csv("fusion_per_sequence.csv", full=True)

if fusion is not None:
    section("FUSION_PER_SEQUENCE NUMERIC SUMMARY")

    numeric = fusion.select_dtypes(include=[np.number])

    if len(numeric.columns):
        add(
            numeric.describe(
                percentiles=[0.25, 0.5, 0.75]
            ).T.to_string()
        )

    # Try useful group summaries automatically.
    categorical_candidates = [
        "method",
        "candidate",
        "model",
        "fusion_method",
        "estimator",
        "variant",
        "source",
    ]

    numeric_candidates = [
        c for c in fusion.columns
        if pd.api.types.is_numeric_dtype(fusion[c])
    ]

    for group_col in categorical_candidates:
        if group_col not in fusion.columns:
            continue

        section(f"FUSION GROUP SUMMARY BY {group_col}")

        try:
            agg = fusion.groupby(group_col)[numeric_candidates].agg(
                ["count", "mean", "median", "std"]
            )
            add(agg.to_string())
        except Exception as exc:
            add(f"Could not aggregate: {exc}")


# ------------------------------------------------------------------
# 4. Terminal diagnostics
# ------------------------------------------------------------------
if terminal is not None:
    section("ADVIO TERMINAL NUMERIC SUMMARY")

    numeric = terminal.select_dtypes(include=[np.number])

    if len(numeric.columns):
        add(
            numeric.describe(
                percentiles=[0.25, 0.5, 0.75]
            ).T.to_string()
        )

    categorical_candidates = [
        "method",
        "candidate",
        "model",
        "variant",
        "sequence_id",
        "fold",
    ]

    numeric_candidates = [
        c for c in terminal.columns
        if pd.api.types.is_numeric_dtype(terminal[c])
    ]

    for group_col in categorical_candidates:
        if group_col not in terminal.columns:
            continue

        # Avoid enormous sequence-wise tables here.
        if group_col == "sequence_id":
            continue

        section(f"TERMINAL GROUP SUMMARY BY {group_col}")

        try:
            agg = terminal.groupby(group_col)[numeric_candidates].agg(
                ["count", "mean", "median", "std"]
            )
            add(agg.to_string())
        except Exception as exc:
            add(f"Could not aggregate: {exc}")


# ------------------------------------------------------------------
# 5. Prediction parquet metadata only
#    Do NOT dump all predictions because they are large.
# ------------------------------------------------------------------
section("PREDICTION PARQUET METADATA")

for name in [
    "advio_predictions_blind.parquet",
    "advio_predictions_evaluated.parquet",
    "perfloc_predictions_blind.parquet",
    "perfloc_predictions_evaluated.parquet",
]:
    p = ROOT / name

    add()
    add(f"--- {name} ---")

    if not p.exists():
        add("FILE NOT FOUND")
        continue

    df = pd.read_parquet(p)

    add(f"shape = {df.shape}")
    add("columns =")
    for c in df.columns:
        add(f"  - {c}")

    # Only show first 3 rows for schema/context.
    add("first_3_rows =")
    add(df.head(3).to_string(index=False))


# ------------------------------------------------------------------
# 6. Cache-build technical record
# ------------------------------------------------------------------
section("FINAL CACHE BUILD RECORD")

for name in ["build_cache.stdout", "build_cache.stderr"]:
    p = ROOT / name
    add()
    add(f"--- {name} ---")

    if p.exists():
        text = p.read_text(
            encoding="utf-8",
            errors="replace"
        )
        add(text if text.strip() else "<EMPTY>")
    else:
        add("FILE NOT FOUND")


# ------------------------------------------------------------------
# Write final report
# ------------------------------------------------------------------
OUT.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

print("=" * 80)
print("FINAL RESULTS PACKAGE CREATED")
print("=" * 80)
print(OUT)
print(f"size = {OUT.stat().st_size / 1024:.1f} KB")

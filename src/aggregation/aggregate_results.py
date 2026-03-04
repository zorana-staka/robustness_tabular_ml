from __future__ import annotations

# Standard library
import argparse
from pathlib import Path

# Third-party
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate corruption results over seeds")
    
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument(
        "--input-csv",
        type=Path,
        default=Path("results/tables/corruption_evaluation_results.csv"),
        help="Raw corruption results (with seed column)",
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/tables/corruption_evaluation_results_agg.csv"),
        help="Aggregated results (mean ± std over seeds)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if not args.input_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {args.input_csv}")

    df = pd.read_csv(args.input_csv)

    required_cols = {
        "dataset",
        "model",
        "corruption",
        "severity",
        "seed",
    }
    metric_cols = [c for c in df.columns if c not in required_cols]

    time_cols = [c for c in metric_cols if "time" in c]
    score_cols = [c for c in metric_cols if c not in time_cols]

    group_cols = ["dataset", "model", "corruption", "severity"]

    # -----------------------------------------------------------------
    # Aggregate metrics
    # -----------------------------------------------------------------
    agg = (
        df.groupby(group_cols)
        .agg(
            **{
                f"{m}_mean": (m, "mean")
                for m in score_cols
            },
            **{
                f"{m}_std": (m, "std")
                for m in score_cols
            },
            **{
                f"{m}_mean": (m, "mean")
                for m in time_cols
            },
        )
        .reset_index()
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(args.out_csv, index=False)

    print("========================================")
    print("Seed aggregation completed")
    print("========================================")
    print(f"Input:  {args.input_csv}")
    print(f"Output: {args.out_csv}")
    print(f"Rows:   {len(agg)}")


if __name__ == "__main__":
    main()

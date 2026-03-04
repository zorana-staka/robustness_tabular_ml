from __future__ import annotations

# Standard library
import argparse
from pathlib import Path

# Third-party
import numpy as np
import pandas as pd
from scipy.stats import t


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate corruption evaluation across seeds with CI.")
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument("--configs", nargs="+", required=True, type=Path, help="Dataset YAML configs")
    p.add_argument("--eval-results", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("results/tables/seed_agg_curves.csv"))
    return p.parse_args()


def compute_ci(mean: float, std: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 1 or np.isnan(std):
        return mean, mean
    t_crit = t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_crit * std / np.sqrt(n)
    return mean - margin, mean + margin


def main() -> None:
    args = parse_args()

    csv_path = args.table_dir_results / args.eval_results
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing: {csv_path}")

    df = pd.read_csv(csv_path)

    needed = {"accuracy", "roc_auc", "pr_auc", "model", "dataset", "corruption", "severity", "seed"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    group_cols = ["dataset", "model", "corruption", "severity"]
    metric_cols = ["accuracy", "roc_auc", "pr_auc"]

    agg = (
        df.groupby(group_cols)[metric_cols]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    # Flatten multiindex columns
    agg.columns = [
        "_".join([c for c in col if c]).rstrip("_") if isinstance(col, tuple) else col
        for col in agg.columns
    ]

    # ---------------------------------------
    # Add 95% confidence intervals
    # ---------------------------------------
    for metric in metric_cols:
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"
        count_col = f"{metric}_count"

        ci_bounds = agg.apply(
            lambda r: compute_ci(float(r[mean_col]), float(r[std_col]), int(r[count_col])),
            axis=1,
        )
        agg[f"{metric}_ci_lower"] = [b[0] for b in ci_bounds]
        agg[f"{metric}_ci_upper"] = [b[1] for b in ci_bounds]

    out_file = args.table_dir_results / args.out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_file, index=False)

    print(f"[OK] Wrote seed-aggregated curves with CI: {out_file.resolve()}")


if __name__ == "__main__":
    main()
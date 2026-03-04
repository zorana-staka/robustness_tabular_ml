from __future__ import annotations

# Standard library
import argparse
from pathlib import Path
import os

# Third-party
import numpy as np
import pandas as pd
from scipy.stats import t


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Aggregate per-seed robustness metrics (mean, std, CI)."
    )
    
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument("--metrics-per-seed", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    return p.parse_args()


def compute_ci(mean: float, std: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 1 or np.isnan(std):
        return mean, mean
    t_crit = t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_crit * std / np.sqrt(n)
    return mean - margin, mean + margin


def main() -> None:
    args = parse_args()

    df = pd.read_csv(os.path.join(args.table_dir_results, args.metrics_per_seed))

    group_cols = ["dataset", "model", "corruption", "metric"]

    agg = (
        df.groupby(group_cols)["rel_auc"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    agg.rename(
        columns={
            "mean": "rel_auc_mean",
            "std": "rel_auc_std",
            "count": "rel_auc_count",
        },
        inplace=True,
    )

    # Compute CI
    ci_bounds = agg.apply(
        lambda r: compute_ci(r["rel_auc_mean"], r["rel_auc_std"], int(r["rel_auc_count"])),
        axis=1,
    )

    agg["rel_auc_ci_lower"] = [b[0] for b in ci_bounds]
    agg["rel_auc_ci_upper"] = [b[1] for b in ci_bounds]

    out_file = args.table_dir_results / args.out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_file, index=False)

    print(f"[OK] Wrote aggregated robustness metrics: {out_file.resolve()}")


if __name__ == "__main__":
    main()
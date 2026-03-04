from __future__ import annotations

# Standard library
import argparse
from pathlib import Path
import os

# Third-party
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute robustness metrics from seed-aggregated corruption curves."
    )
    
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument(
        "--curves",
        required=True,
        type=Path,
        help="Path to seed_agg_curves.csv",
    )
    p.add_argument(
        "--training",
        required=True,
        type=Path,
        help="Path to training_results.csv",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("results/tables/robustness_metrics.csv"),
        help="Output CSV path",
    )
    return p.parse_args()


def trapz_auc(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute area under curve using trapezoidal rule.
    Assumes x is sorted.
    """
    return float(np.trapezoid(y, x))


def trapz_auc_with_uncertainty(
    x: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
) -> tuple[float, float]:
    """
    Approximate uncertainty of AUC by integrating
    upper/lower performance envelopes.
    """
    auc_mean = trapz_auc(x, y_mean)
    auc_upper = trapz_auc(x, y_mean + y_std)
    auc_lower = trapz_auc(x, y_mean - y_std)
    auc_std = 0.5 * abs(auc_upper - auc_lower)
    return auc_mean, auc_std


def main() -> None:
    args = parse_args()

    curves = pd.read_csv(os.path.join(args.table_dir_results, args.curves))
    train = pd.read_csv(os.path.join(args.table_dir_results,args.training))

    if "timestamp" in train.columns:
        train = (
            train.sort_values("timestamp")
            .groupby(["dataset", "model"], as_index=False)
            .tail(1)
        )

    base = train.set_index(["dataset", "model"])[
        ["accuracy", "roc_auc", "pr_auc"]
    ]

    metrics = ["accuracy", "roc_auc", "pr_auc"]
    out_rows: list[dict] = []

    # Computing robustness metrics
    for (ds, model, corr), df in curves.groupby(
        ["dataset", "model", "corruption"]
    ):
        if (ds, model) not in base.index:
            continue

        df = df.sort_values("severity")
        x = df["severity"].to_numpy()

        if len(x) < 2:
            continue

        x_min, x_max = float(x.min()), float(x.max())
        x_range = x_max - x_min
        if x_range <= 0:
            continue

        for m in metrics:
            y_mean = df[f"{m}_mean"].to_numpy()
            y_std = (
                df[f"{m}_std"].to_numpy()
                if f"{m}_std" in df.columns
                else np.zeros_like(y_mean)
            )

            auc_raw, auc_std_raw = trapz_auc_with_uncertainty(
                x, y_mean, y_std
            )

            auc_avg = auc_raw / x_range
            auc_std = auc_std_raw / x_range

            baseline = float(base.loc[(ds, model), m])

            rel_auc = auc_avg / baseline if baseline != 0 else np.nan
            rel_auc_std = auc_std / baseline if baseline != 0 else np.nan

            y_at_max = float(y_mean[-1])
            drop_at_max = (
                (baseline - y_at_max) / baseline
                if baseline != 0
                else np.nan
            )

            worst = float(np.min(y_mean))

            out_rows.append(
                {
                    "dataset": ds,
                    "model": model,
                    "corruption": corr,
                    "metric": m,
                    "severity_min": x_min,
                    "severity_max": x_max,
                    "baseline": baseline,
                    "auc_avg": auc_avg,
                    "auc_std": auc_std,
                    "rel_auc": rel_auc,
                    "rel_auc_std": rel_auc_std,
                    "drop_at_max": drop_at_max,
                    "worst": worst,
                }
            )

    out_df = pd.DataFrame(out_rows)
    out_file = Path(os.path.join(args.table_dir_results, args.out))
    args.table_dir_results.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_file, index=False)

    print(f"[OK] Wrote robustness metrics: {out_file.resolve()}")


if __name__ == "__main__":
    main()

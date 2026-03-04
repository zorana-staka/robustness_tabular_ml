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
        description="Compute robustness metrics (rel-AUC) per seed."
    )

    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument(
        "--eval-results",
        required=True,
        type=Path,
        help="Path to corruption_evaluation_results.csv",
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
        default=Path("results/tables/robustness_metrics_per_seed.csv"),
        help="Output CSV path",
    )
    return p.parse_args()


def trapz_auc(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute area under curve using trapezoidal rule.
    Assumes x is sorted.
    """
    return float(np.trapezoid(y, x))


def main() -> None:
    args = parse_args()

    eval_df = pd.read_csv(os.path.join(args.table_dir_results, args.eval_results))
    train_df = pd.read_csv(os.path.join(args.table_dir_results, args.training))

    # Deterministic clean baseline
    base = train_df.set_index(["dataset", "model"])[
        ["accuracy", "roc_auc", "pr_auc"]
    ]

    metrics = ["accuracy", "roc_auc", "pr_auc"]

    out_rows: list[dict] = []

    # ------------------------------------------------------------
    # Group by dataset, model, corruption, seed
    # ------------------------------------------------------------
    for (ds, model, corr, seed), df in eval_df.groupby(
        ["dataset", "model", "corruption", "seed"]
    ):

        if (ds, model) not in base.index:
            continue

        # Sort by severity
        df = df.sort_values("severity")

        # -------------------------------
        # EXCLUDE severity == 0
        # -------------------------------
        df_corr = df[df["severity"] > 0].copy()

        # Need at least two corruption points
        if len(df_corr) < 2:
            continue

        x = df_corr["severity"].to_numpy()
        x_min, x_max = float(x.min()), float(x.max())
        x_range = x_max - x_min
        if x_range <= 0:
            continue

        for m in metrics:
            y = df_corr[m].to_numpy()

            auc_raw = trapz_auc(x, y)
            auc_avg = auc_raw / x_range

            baseline = float(base.loc[(ds, model), m])

            rel_auc = auc_avg / baseline if baseline != 0 else np.nan

            # Still compute drop at max severity (corrupted only)
            y_at_max = float(y[-1])
            drop_at_max = (
                (baseline - y_at_max) / baseline
                if baseline != 0
                else np.nan
            )

            worst = float(np.min(y))

            out_rows.append(
                {
                    "dataset": ds,
                    "model": model,
                    "corruption": corr,
                    "seed": seed,
                    "metric": m,
                    "severity_min": x_min,
                    "severity_max": x_max,
                    "baseline": baseline,
                    "auc_avg": auc_avg,
                    "rel_auc": rel_auc,
                    "drop_at_max": drop_at_max,
                    "worst": worst,
                }
            )

    out_df = pd.DataFrame(out_rows)

    out_file = args.table_dir_results / args.out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_file, index=False)

    print(f"[OK] Wrote per-seed robustness metrics (severity>0 only): {out_file.resolve()}")


if __name__ == "__main__":
    main()
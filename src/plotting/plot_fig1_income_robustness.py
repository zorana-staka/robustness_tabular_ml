from __future__ import annotations

# Standard library
import argparse
from pathlib import Path
import os

# Third-party
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Figure 1: Income robustness curves (Logistic Regression)"
    )
    p.add_argument(
        "--curves",
        required=True,
        type=Path,
        help="Path to seed_agg_curves.csv",
    )
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument(
        "--outdir",
        required=True,
        type=Path,
        help="Directory to save the figure",
    )
    p.add_argument(
        "--metric",
        default="accuracy",
        choices=["accuracy", "roc_auc", "pr_auc"],
        help="Metric to plot (default: accuracy)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(os.path.join(args.table_dir_results, args.curves))

    dataset = "income"
    model = "logreg"

    corruptions = [
        "missingness",
        "value_noise",
        "outlier_injection",
        "label_flipping",
    ]

    metric_mean = f"{args.metric}_mean"
    metric_ci_lower = f"{args.metric}_ci_lower"
    metric_ci_upper = f"{args.metric}_ci_upper"
    metric_std = f"{args.metric}_std"

    df = df[
        (df["dataset"] == dataset)
        & (df["model"] == model)
        & (df["corruption"].isin(corruptions))
    ]

    if df.empty:
        raise RuntimeError("No data found for Figure 1 (check inputs).")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    axes = axes.flatten()

    for ax, corr in zip(axes, corruptions):
        sub = df[df["corruption"] == corr].sort_values("severity")

        x = sub["severity"].values
        y = sub[metric_mean].values

        # Prefer CI shading
        if metric_ci_lower in sub.columns and metric_ci_upper in sub.columns:
            y_lower = sub[metric_ci_lower].values
            y_upper = sub[metric_ci_upper].values
        else:
            # Fallback to std if CI not available
            y_std = sub[metric_std].values
            y_lower = y - y_std
            y_upper = y + y_std

        ax.plot(x, y, marker="o", linewidth=2)
        ax.fill_between(
            x,
            y_lower,
            y_upper,
            alpha=0.25,
        )

        ax.set_title(corr.replace("_", " ").title())
        ax.set_xlabel("Severity")
        ax.set_ylabel(args.metric.replace("_", "-").upper())
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()

    args.outdir.mkdir(parents=True, exist_ok=True)
    out_path = args.outdir / "figure1_income_robustness.png"

    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"[OK] Saved Figure 1 to {out_path.resolve()}")


if __name__ == "__main__":
    main()
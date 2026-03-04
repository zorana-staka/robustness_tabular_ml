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
        description="Figure 2: Model robustness under missingness (Heloc dataset)"
    )
    p.add_argument(
        "--curves",
        required=True,
        type=Path,
        help="Seed-aggregated robustness curves CSV",
    )
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument(
        "--outdir",
        required=True,
        type=Path,
        help="Output directory for plots",
    )
    p.add_argument(
        "--metric",
        default="accuracy",
        choices=["accuracy", "roc_auc", "pr_auc"],
        help="Metric to plot (default: accuracy)",
    )
    return p.parse_args()


def plot_model_comparison_missingness(
    df: pd.DataFrame,
    outdir: Path,
    metric: str,
):
    dataset = "heloc"
    corruption = "missingness"
    models = ["logreg", "dt", "rf", "gb", "xgb", "lgbm", "ftt"]

    df = df[
        (df["dataset"] == dataset)
        & (df["corruption"] == corruption)
        & (df["model"].isin(models))
    ]

    if df.empty:
        raise ValueError("No data found for Heloc + missingness")

    metric_mean = f"{metric}_mean"
    metric_ci_lower = f"{metric}_ci_lower"
    metric_ci_upper = f"{metric}_ci_upper"
    metric_std = f"{metric}_std"

    plt.figure(figsize=(7, 5))

    for model in models:
        sub = df[df["model"] == model].sort_values("severity")

        x = sub["severity"].values
        y = sub[metric_mean].values

        # Prefer CI shading
        if metric_ci_lower in sub.columns and metric_ci_upper in sub.columns:
            y_lower = sub[metric_ci_lower].values
            y_upper = sub[metric_ci_upper].values
        else:
            # Fallback to std
            y_std = sub[metric_std].values
            y_lower = y - y_std
            y_upper = y + y_std

        plt.plot(x, y, marker="o", linewidth=2, label=model.upper())
        plt.fill_between(x, y_lower, y_upper, alpha=0.15)

    plt.xlabel("Missingness severity")
    plt.ylabel(metric.replace("_", "-").upper())
    plt.legend(
        title="Model",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        frameon=False,
    )
    plt.grid(True, alpha=0.3)

    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / f"figure2_heloc_missingness_{metric}.png"

    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()

    return outpath


def main():
    args = parse_args()

    df = pd.read_csv(os.path.join(args.table_dir_results, args.curves))
    outpath = plot_model_comparison_missingness(df, args.outdir, args.metric)

    print(f"[OK] Saved Figure 2 to {outpath.resolve()}")


if __name__ == "__main__":
    main()
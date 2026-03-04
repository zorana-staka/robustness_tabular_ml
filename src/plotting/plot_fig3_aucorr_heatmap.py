from __future__ import annotations

# Standard library
import argparse
from pathlib import Path
import os

# Third-party
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Figure 3: Robustness heatmap (models × corruptions), averaged over datasets"
    )
    p.add_argument("--metrics", required=True, type=Path, help="robustness_metrics.csv")
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument(
        "--metric",
        default="accuracy",
        choices=["accuracy", "roc_auc", "pr_auc"],
        help="Base metric used for robustness computation",
    )
    p.add_argument(
        "--value-col",
        default="rel_auc_mean",
        choices=["rel_auc_mean", "auc_avg_mean", "drop_at_max_mean", "worst_mean", "baseline"],
        help="Robustness statistic to visualize",
    )
    p.add_argument("--outdir", required=True, type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(os.path.join(args.table_dir_results, args.metrics))
    df = df[df["metric"] == args.metric].copy()

    if df.empty:
        raise RuntimeError("No robustness data found for selected metric.")

    # ------------------------------------------------------------
    # Aggregate over datasets → model × corruption matrix
    # ------------------------------------------------------------
    mat = (
        df.groupby(["model", "corruption"])[args.value_col]
        .mean()
        .reset_index()
        .pivot(index="model", columns="corruption", values=args.value_col)
    )

    # Consistent model ordering
    model_order = ["logreg", "dt", "rf", "gb", "xgb", "lgbm", "ftt"]
    mat = mat.reindex([m for m in model_order if m in mat.index])

    # Optional corruption ordering (if desired)
    corruption_order = [
        "missingness",
        "value_noise",
        "outlier_injection",
        "distribution_shift",
        "feature_masking",
        "category_swap",
        "label_flipping",
    ]
    mat = mat[[c for c in corruption_order if c in mat.columns]]

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------
    sns.set(style="white", font_scale=1.0)

    fig, ax = plt.subplots(figsize=(11, 5))

    # Adaptive color scaling
    vmin = np.nanmin(mat.values)
    vmax = np.nanmax(mat.values)

    sns.heatmap(
        mat,
        ax=ax,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        linewidths=0.5,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": args.value_col},
    )

    ax.set_xlabel("Corruption type")
    ax.set_ylabel("Model")

    plt.xticks(rotation=30, ha="right")

    plt.tight_layout()
    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"figure3_heatmap_{args.metric}_{args.value_col}.png"

    fig.savefig(out, dpi=300)
    plt.close(fig)

    print(f"[OK] Saved Figure 3 to {out.resolve()}")


if __name__ == "__main__":
    main()
from __future__ import annotations

# Standard library
import argparse
from pathlib import Path
import os

# Third-party
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Paired Wilcoxon tests on per-seed robustness metrics with BH-FDR + effect sizes."
    )
    
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument("--metrics-per-seed", required=True, type=Path, help="robustness_metrics_per_seed.csv")
    p.add_argument("--out", required=True, type=Path, help="Output CSV path")
    p.add_argument("--alpha", type=float, default=0.05, help="FDR level (q) for BH")
    p.add_argument(
        "--alternative",
        type=str,
        default="two-sided",
        choices=["two-sided", "greater", "less"],
        help="Wilcoxon alternative",
    )
    return p.parse_args()


def bh_fdr(pvals: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Benjamini–Hochberg FDR across ALL tests.
    Returns adjusted p-values and reject decisions at level q.
    """
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    ranks = np.arange(1, m + 1)

    p_adj_ranked = ranked * m / ranks
    p_adj_ranked = np.minimum.accumulate(p_adj_ranked[::-1])[::-1]
    p_adj_ranked = np.clip(p_adj_ranked, 0.0, 1.0)

    thresh = (ranks / m) * q
    ok = ranked <= thresh
    reject_ranked = np.zeros_like(ok, dtype=bool)
    if np.any(ok):
        k = np.max(np.where(ok)[0])
        reject_ranked[: k + 1] = True

    p_adj = np.empty_like(p_adj_ranked)
    reject = np.empty_like(reject_ranked)
    p_adj[order] = p_adj_ranked
    reject[order] = reject_ranked
    return p_adj, reject


def rank_biserial_from_w(W: float, n: int) -> float:
    """
    Rank-biserial correlation from Wilcoxon W statistic.
    Using SciPy's wilcoxon stat (sum of ranks of positive differences).
    RBC in [-1, 1], magnitude = effect size.
    """
    if n <= 0:
        return np.nan
    return float(1.0 - (2.0 * W) / (n * (n + 1)))


def main() -> None:
    args = parse_args()

    df = pd.read_csv(os.path.join(args.table_dir_results, args.metrics_per_seed))

    needed = {"dataset", "model", "corruption", "seed", "metric", "rel_auc"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{args.metrics_per_seed} missing columns: {sorted(missing)}")

    df["rel_auc"] = pd.to_numeric(df["rel_auc"], errors="coerce")

    results: list[dict] = []

    # Claims at dataset × corruption × metric level
    for (ds, corr, metric), g in df.groupby(["dataset", "corruption", "metric"], sort=True):
        pivot = g.pivot_table(index="seed", columns="model", values="rel_auc", aggfunc="mean")

        models = sorted([m for m in pivot.columns if pivot[m].notna().any()])

        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                a, b = models[i], models[j]
                sub = pivot[[a, b]].dropna()
                n = len(sub)
                if n < 3:
                    continue

                x = sub[a].to_numpy()
                y = sub[b].to_numpy()
                diffs = y - x

                # Handle degenerate all-zero differences (avoids SciPy warning)
                if np.allclose(diffs, 0.0):
                    W = 0.0
                    p = 1.0
                    rbc = 0.0
                else:
                    W, p = wilcoxon(x, y, alternative=args.alternative, zero_method="wilcox")
                    rbc = rank_biserial_from_w(float(W), int(n))

                results.append(
                    {
                        "dataset": ds,
                        "corruption": corr,
                        "metric": metric,
                        "model_a": a,
                        "model_b": b,
                        "n_pairs": int(n),
                        "wilcoxon_W": float(W),
                        "p_value": float(p),
                        # Effect sizes
                        "median_diff_b_minus_a": float(np.median(diffs)),
                        "mean_diff_b_minus_a": float(np.mean(diffs)),
                        "rank_biserial_r": float(rbc),
                    }
                )

    out = pd.DataFrame(results)
    if out.empty:
        raise RuntimeError("No tests produced. Check per-seed file integrity.")

    # BH-FDR across ALL tests
    pvals = out["p_value"].to_numpy(dtype=float)
    p_adj, reject = bh_fdr(pvals, q=args.alpha)
    out["p_value_bh"] = p_adj
    out["reject_bh"] = reject

    out = out.sort_values(["metric", "dataset", "corruption", "p_value_bh", "p_value"], ascending=True)

    out_file = args.table_dir_results / args.out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_file, index=False)
    print(f"[OK] Wrote statistical tests: {out_file.resolve()}")


if __name__ == "__main__":
    main()
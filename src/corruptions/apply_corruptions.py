from __future__ import annotations

# Standard library
import argparse
from pathlib import Path

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.registry import CORRUPTION_REGISTRY
from src.utils import (
    setup_logger,
    load_config,
    binarize_label,
    extract_label,
    normalize_feature_columns,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Apply a single corruption to test data (feature or label)."
    )

    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--split-dir", required=True, type=Path)
    p.add_argument("--corrupted-dir", required=True, type=Path)
    p.add_argument("--corruption", required=True)
    p.add_argument("--severity", required=True, type=float)
    p.add_argument("--random-state", type=int, default=42)

    return p.parse_args()


def build_corruption(name: str, severity: float, random_state: int):
    if name not in CORRUPTION_REGISTRY:
        raise ValueError(f"Unknown corruption: {name}")

    entry = CORRUPTION_REGISTRY[name]
    cls = entry["class"]

    return cls(severity=severity, random_state=random_state)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    dataset = cfg["dataset_name"]

    tag = f"{args.corruption}_s{args.severity}_seed{args.random_state}"
    logger_name = tag
    logger = setup_logger(logger_name)

    logger.info("Starting corruption application")
    logger.info(f"Dataset config: {args.config.resolve()}")
    logger.info(f"Split dir: {args.split_dir}")
    logger.info(f"Corruption dir: {args.corrupted_dir}")
    logger.info(f"Corruption: {args.corruption}")
    logger.info(f"Severity: {args.severity}")
    logger.info(f"Random state: {args.random_state}")

    df = pd.read_csv(
        cfg["data_path"],
        header=None if "index" in cfg["label"] else "infer",
    )

    test_idx = np.load(Path(args.split_dir) / f"{dataset}_test_idx.npy")
    df_test = df.iloc[test_idx].copy()

    entry = CORRUPTION_REGISTRY[args.corruption]
    corr_type = entry["type"]  # "feature" or "label"

    corruption = build_corruption(
        args.corruption,
        args.severity,
        args.random_state,
    )

    out_dir = Path(args.corrupted_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if corr_type == "feature":
        if "column" in cfg["label"]:
            X_test = df_test.drop(columns=[cfg["label"]["column"]])
        else:
            X_test = df_test.drop(df_test.columns[cfg["label"]["index"]], axis=1)

        X_test = normalize_feature_columns(X_test)
        logger.info(f"Test features shape: {X_test.shape}")

        X_corr = corruption(X_test)

        out_file = out_dir / f"{dataset}_{tag}.parquet"
        X_corr.to_parquet(out_file)

        frac_nan = X_corr.isna().mean().mean()
        logger.info(f"Mean missing fraction: {frac_nan:.4f}")
        logger.info(f"Saved corrupted features to: {out_file.resolve()}")

    elif corr_type == "label":
        y_raw = extract_label(df_test, cfg["label"])
        y = binarize_label(y_raw, cfg["label"]["positive_label"])

        logger.info(f"Label shape: {y.shape}")
        logger.info(f"Positive rate before: {y.mean():.4f}")

        y_corr = corruption(y)

        logger.info(f"Positive rate after: {np.mean(y_corr):.4f}")

        out_file = out_dir / f"{dataset}_{tag}_labels.parquet"
        pd.DataFrame({"label": y_corr}).to_parquet(out_file)

        logger.info(f"Saved corrupted labels to: {out_file.resolve()}")

    else:
        raise ValueError(f"Unknown corruption type: {corr_type}")

    logger.info("Corruption application completed successfully")


if __name__ == "__main__":
    main()

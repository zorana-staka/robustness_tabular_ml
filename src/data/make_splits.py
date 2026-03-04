from __future__ import annotations

# ===============================
# Standard library
# ===============================
import argparse
from pathlib import Path

# ===============================
# Third-party
# ===============================
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ===============================
# Local
# ===============================
from src.utils import setup_logger, load_config, binarize_label


# ============================================================
# Argument parsing
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Create and save stratified train/test split indices."
    )

    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--splits-dir", required=True, type=Path)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)

    return p.parse_args()


# ============================================================
# Extract stratification labels
# ============================================================

def extract_stratify_labels(df: pd.DataFrame, label_cfg: dict) -> np.ndarray:
    """
    Extract labels for stratification.

    If binary classification:
        use binarized labels (same as training protocol).
    Otherwise:
        use raw labels.
    """

    if "column" in label_cfg:
        y_raw = df[label_cfg["column"]]
    elif "index" in label_cfg:
        y_raw = df.iloc[:, label_cfg["index"]]
    else:
        raise ValueError("Label config must contain 'column' or 'index'")

    # If binary task defined with positive_label → binarize
    if "positive_label" in label_cfg:
        y = binarize_label(y_raw, label_cfg["positive_label"])
    else:
        y = y_raw.to_numpy()

    y = np.asarray(y)

    if np.unique(y).size < 2:
        raise ValueError("Stratified splitting requires at least two distinct labels")

    return y


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    dataset_name = cfg["dataset_name"]

    logger = setup_logger(logger_name=f"{dataset_name}_split")

    logger.info("Starting split creation")
    logger.info(f"Dataset config: {args.config.resolve()}")
    logger.info(f"Split dir: {args.splits_dir}")
    logger.info(f"Test size: {args.test_size}")
    logger.info(f"Random state: {args.random_state}")

    df = pd.read_csv(
        cfg["data_path"],
        header=None if "index" in cfg["label"] else "infer",
    )

    logger.info(f"Loaded dataset with shape {df.shape}")

    y = extract_stratify_labels(df, cfg["label"])
    idx = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        idx,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
        shuffle=True,
    )

    # ========================================================
    # Save indices
    # ========================================================

    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_path = splits_dir / f"{dataset_name}_train_idx.npy"
    test_path = splits_dir / f"{dataset_name}_test_idx.npy"

    np.save(train_path, train_idx)
    np.save(test_path, test_idx)

    # ========================================================
    # Logging distribution
    # ========================================================

    def log_distribution(name: str, indices: np.ndarray):
        labels, counts = np.unique(y[indices], return_counts=True)
        total = len(indices)

        logger.info(f"{name} label distribution:")
        for lbl, cnt in zip(labels, counts):
            logger.info(
                f"  class={lbl} | count={cnt} | proportion={cnt/total:.4f}"
            )

    logger.info("Split created successfully")
    logger.info(f"Total samples: {len(y)}")
    logger.info(f"Train size: {len(train_idx)}")
    logger.info(f"Test size:  {len(test_idx)}")
    logger.info(f"Consistency check: {len(y) == len(train_idx) + len(test_idx)}")

    log_distribution("Train", train_idx)
    log_distribution("Test", test_idx)

    logger.info(f"Saved train indices to: {train_path.resolve()}")
    logger.info(f"Saved test  indices to: {test_path.resolve()}")
    logger.info("Split creation completed")


if __name__ == "__main__":
    main()
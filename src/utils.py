from __future__ import annotations

# Standard library
import csv
import logging
import os
from pathlib import Path

# Third-party
import numpy as np
import pandas as pd
import yaml


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)
    

def load_settings(path: Path = Path("configs/settings.yaml")) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)
    

def extract_label(df: pd.DataFrame, label_cfg: dict) -> pd.Series:
    if "column" in label_cfg:
        return df[label_cfg["column"]]
    elif "index" in label_cfg:
        return df.iloc[:, label_cfg["index"]]
    else:
        raise ValueError("Label config must contain 'column' or 'index'")


def append_results_csv(results_dir: Path, filename: str, row: dict):
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(os.path.join(results_dir, filename))
    exists = csv_path.exists()

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def normalize_feature_columns(X: pd.DataFrame) -> pd.DataFrame:
    if all(isinstance(c, (int, np.integer)) for c in X.columns):
        X = X.copy()
        X.columns = [f"f{i}" for i in range(X.shape[1])]
    return X


def config_hash(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def binarize_label(y_raw: pd.Series, positive_label):
    """
    Convert labels to {0,1} exactly as in training.
    """
    y_num = pd.to_numeric(y_raw, errors="coerce")

    if y_num.notna().all():
        return (y_num == positive_label).astype(int)
    else:
        return (y_raw.astype(str) == str(positive_label)).astype(int)


def setup_logger(
    logger_name: str,
    logs_dir: Path | None = None,
    level=logging.INFO,
):
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logs_dir / f"{logger_name}.log")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger



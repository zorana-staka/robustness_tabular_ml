from __future__ import annotations

# ===============================
# Standard library
# ===============================
import argparse
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# ===============================
# Third-party
# ===============================
import numpy as np
import pandas as pd
import joblib
import yaml

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
)

# ===============================
# Local
# ===============================
from src.corruptions.registry import CORRUPTION_REGISTRY, SEEDS
from src.utils import setup_logger, binarize_label, config_hash


# ============================================================
# Argument parsing
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate all corruptions (parallel)")

    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--split-dir", required=True, type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument("--eval-results", required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--workers", type=int, default=4)

    return p.parse_args()


# ============================================================
# Helpers
# ============================================================

def load_split(cfg: dict, split_dir: Path):
    name = cfg["dataset_name"]
    train_idx = np.load(split_dir / f"{name}_train_idx.npy")
    test_idx = np.load(split_dir / f"{name}_test_idx.npy")
    return train_idx, test_idx


def extract_X_y(df: pd.DataFrame, cfg: dict):
    label_cfg = cfg["label"]

    if "index" in label_cfg:
        y = df.iloc[:, label_cfg["index"]]
        X = df.drop(df.columns[label_cfg["index"]], axis=1)
    else:
        y = df[label_cfg["column"]]
        X = df.drop(columns=[label_cfg["column"]])

    return X.reset_index(drop=True), y.reset_index(drop=True)


def compute_metrics_sklearn(model, X, y):
    y = np.asarray(y)

    try:
        proba = model.predict_proba(X)[:, 1]
    except Exception:
        proba = None

    pred = model.predict(X)
    acc = accuracy_score(y, pred)

    if proba is not None and len(np.unique(y)) > 1:
        auc = roc_auc_score(y, proba)
        ap = average_precision_score(y, proba)
    else:
        auc = np.nan
        ap = np.nan

    return acc, auc, ap


# ============================================================
# Worker function (runs inside process)
# ============================================================

def run_one_evaluation(args):
    (
        corr_name,
        entry,
        severity,
        seed,
        X_test,
        y_test,
        model_path,
        models_dir,
        dataset_name,
        model_name,
        cfg_hash,
    ) = args

    # -------------------------
    # Apply corruption
    # -------------------------
    CorrClass = entry["class"]
    corr_type = entry["type"]

    corr = CorrClass(severity=severity, random_state=seed)

    if corr_type == "feature":
        X_corr = corr(X_test)
        y_corr = y_test
    elif corr_type == "label":
        X_corr = X_test
        y_corr = corr(y_test)
    else:
        raise ValueError(f"Unknown corruption type: {corr_type}")

    # -------------------------
    # Load model inside worker
    # -------------------------
    if model_name != "ftt":

        model = joblib.load(model_path)

        start = time.time()
        acc, auc, ap = compute_metrics_sklearn(model, X_corr, y_corr)
        elapsed = time.time() - start

    else:
        # ===============================
        # FT-Transformer branch
        # ===============================
        import torch
        from src.models.ft_transformer import (
            FTTransformerClassifier,
            FTTransformerConfig,
        )

        weights_path = model_path
        preprocess_path = models_dir / f"{dataset_name}_ftt_preprocess.joblib"

        bundle = torch.load(weights_path, map_location="cpu")
        preprocess = joblib.load(preprocess_path)

        num_cols = preprocess["num_cols"]
        cat_cols = preprocess["cat_cols"]
        num_imputer = preprocess["num_imputer"]
        num_scaler = preprocess["num_scaler"]
        cat_imputer = preprocess["cat_imputer"]
        cat_encoder = preprocess["cat_encoder"]

        # Numeric preprocessing
        if num_cols:
            Xn = num_scaler.transform(
                num_imputer.transform(X_corr[num_cols])
            ).astype(np.float32)
        else:
            Xn = np.zeros((len(X_corr), 0), dtype=np.float32)

        # Categorical preprocessing
        if cat_cols:
            Xc_raw = cat_imputer.transform(X_corr[cat_cols])
            Xc = cat_encoder.transform(Xc_raw).astype(np.int64) + 1
            Xc[Xc < 0] = 0
        else:
            Xc = np.zeros((len(X_corr), 0), dtype=np.int64)

        cfg_ftt = FTTransformerConfig(**bundle["ftt_config"])

        ftt = FTTransformerClassifier(
            n_num=bundle["n_num"],
            cat_cardinalities=bundle["cat_cardinalities"],
            cfg=cfg_ftt,
        )

        ftt.model.load_state_dict(bundle["state_dict"])

        start = time.time()
        proba = ftt.predict_proba(Xn, Xc)[:, 1]
        elapsed = time.time() - start

        acc = accuracy_score(y_corr, (proba >= 0.5).astype(int))

        if len(np.unique(y_corr)) > 1:
            auc = roc_auc_score(y_corr, proba)
            ap = average_precision_score(y_corr, proba)
        else:
            auc = np.nan
            ap = np.nan

    return {
        "dataset": dataset_name,
        "model": model_name,
        "corruption": corr_name,
        "corruption_type": corr_type,
        "severity": severity,
        "seed": seed,
        "accuracy": acc,
        "roc_auc": auc,
        "pr_auc": ap,
        "eval_time_sec": elapsed,
        "config_hash": cfg_hash,
    }


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))

    logger = setup_logger(
        logger_name=f"eval_{cfg['dataset_name']}_{args.model}"
    )

    logger.info("Starting PARALLEL corruption evaluation")
    logger.info(f"Dataset: {cfg['dataset_name']}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Workers: {args.workers}")

    cfg_hash = config_hash(args.config)

    df = pd.read_csv(cfg["data_path"])
    _, test_idx = load_split(cfg, args.split_dir)

    X, y = extract_X_y(df, cfg)

    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test_raw = y.iloc[test_idx].reset_index(drop=True)
    y_test = binarize_label(
        y_test_raw,
        cfg["label"]["positive_label"],
    )

    # Determine model path
    if args.model == "ftt":
        model_path = (
            Path(args.models_dir)
            / f"{cfg['dataset_name']}_ftt.pt"
        )
    else:
        model_path = (
            Path(args.models_dir)
            / f"{cfg['dataset_name']}_{args.model}.joblib"
        )

    logger.info(f"Using model file: {model_path.resolve()}")

    # Prepare jobs
    jobs = []

    for corr_name, entry in CORRUPTION_REGISTRY.items():
        for severity in entry["severities"]:
            for seed in SEEDS:
                jobs.append((
                    corr_name,
                    entry,
                    severity,
                    seed,
                    X_test,
                    y_test,
                    model_path,
                    Path(args.models_dir),
                    cfg["dataset_name"],
                    args.model,
                    cfg_hash,
                ))

    logger.info(f"Total evaluation jobs: {len(jobs)}")

    rows = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_one_evaluation, job) for job in jobs]

        for i, f in enumerate(as_completed(futures), 1):
            rows.append(f.result())
            if i % 50 == 0 or i == len(futures):
                logger.info(f"Completed {i}/{len(futures)} evaluations")

    out_dir = Path(args.table_dir_results)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / args.eval_results

    df_out = pd.DataFrame(rows)

    if out_path.exists():
        df_out = pd.concat(
            [pd.read_csv(out_path), df_out],
            ignore_index=True,
        )

    df_out.to_csv(out_path, index=False)

    logger.info(f"Saved results to {out_path.resolve()}")
    logger.info("Parallel evaluation completed successfully")


if __name__ == "__main__":
    main()
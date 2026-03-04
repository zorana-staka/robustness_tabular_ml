from __future__ import annotations

# Standard library
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

# Third-party
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

# Optional modern baselines
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

import torch

# Local
from src.utils import (
    append_results_csv,
    binarize_label,
    config_hash,
    extract_label,
    format_duration,
    load_config,
    normalize_feature_columns,
    setup_logger,
)

from src.models.ft_transformer import FTTransformerClassifier, FTTransformerConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train clean baseline models")

    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--split-dir", required=True, type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--table-dir-results", required=True, type=Path)
    p.add_argument("--table-results", required=True, type=Path)
    p.add_argument(
        "--model",
        required=True,
        choices=["logreg", "dt", "rf", "gb", "xgb", "lgbm", "ftt"],
    )
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu", help="FTT device (cpu/cuda)")

    return p.parse_args()


def build_model(name: str, random_state: int):
    if name == "logreg":
        return LogisticRegression(max_iter=1000, solver="lbfgs")
    if name == "dt":
        return DecisionTreeClassifier(random_state=random_state)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=1)
    if name == "gb":
        return GradientBoostingClassifier(random_state=random_state)

    # Modern GBDT
    if name == "xgb":
        return XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            min_child_weight=1.0,
            gamma=0.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,  # reproducibility
            random_state=random_state,
        )
    if name == "lgbm":
        return LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary",
            n_jobs=1,  # reproducibility
            random_state=random_state,
        )

    raise ValueError(f"Unknown model: {name}")


def compute_metrics(y_true: np.ndarray, proba_pos: np.ndarray) -> tuple[float, float, float]:
    pred = (proba_pos >= 0.5).astype(int)
    acc = accuracy_score(y_true, pred)
    auc = roc_auc_score(y_true, proba_pos)
    ap = average_precision_score(y_true, proba_pos)
    return acc, auc, ap


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    dataset_name = cfg["dataset_name"]

    logger = setup_logger(logger_name=f"{dataset_name}_{args.model}.log")

    logger.info("Starting baseline training")
    logger.info(f"Dataset config: {args.config.resolve()}")
    logger.info(f"Split dir: {args.split_dir}")
    logger.info(f"Models dir: {args.models_dir}")
    logger.info(f"Results table dir: {args.table_dir_results}")
    logger.info(f"Results table: {args.table_results}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Random state: {args.random_state}")

    cfg_hash = config_hash(args.config)
    logger.info(f"Config hash: {cfg_hash}")

    df = pd.read_csv(
        cfg["data_path"],
        header=None if "index" in cfg["label"] else "infer",
    )

    train_idx = np.load(Path(args.split_dir) / f"{dataset_name}_train_idx.npy")
    test_idx = np.load(Path(args.split_dir) / f"{dataset_name}_test_idx.npy")

    df_train = df.iloc[train_idx].copy()
    df_test = df.iloc[test_idx].copy()

    y_train_raw = extract_label(df_train, cfg["label"])
    y_test_raw = extract_label(df_test, cfg["label"])
    pos_label = cfg["label"]["positive_label"]

    y_train = binarize_label(y_train_raw, pos_label).astype(int)
    y_test = binarize_label(y_test_raw, pos_label).astype(int)

    logger.info(f"Train size: {len(y_train)} | Test size: {len(y_test)}")
    logger.info(f"Positive rate (train): {y_train.mean():.4f}")
    logger.info(f"Positive rate (test): {y_test.mean():.4f}")

    # Separate features/label
    if "column" in cfg["label"]:
        X_train = df_train.drop(columns=[cfg["label"]["column"]])
        X_test = df_test.drop(columns=[cfg["label"]["column"]])
    else:
        idx = cfg["label"]["index"]
        X_train = df_train.drop(df_train.columns[idx], axis=1)
        X_test = df_test.drop(df_test.columns[idx], axis=1)

    X_train = normalize_feature_columns(X_train)
    X_test = normalize_feature_columns(X_test)

    cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # Branch A: sklearn-like pipelines (logreg/dt/rf/gb/xgb/lgbm)
    # ============================================================
    if args.model != "ftt":
        transformers = []

        if num_cols:
            num_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()) if args.model == "logreg" else ("passthrough", "passthrough"),
                ]
            )
            transformers.append(("num", num_pipe, num_cols))

        if cat_cols:
            cat_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]
            )
            transformers.append(("cat", cat_pipe, cat_cols))

        preprocess = ColumnTransformer(transformers)
        model = build_model(args.model, args.random_state)

        clf = Pipeline(
            [
                ("preprocess", preprocess),
                ("model", model),
            ]
        )

        logger.info("Training started")
        t0 = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - t0
        logger.info(f"Training finished in {format_duration(train_time)}")

        model_path = models_dir / f"{dataset_name}_{args.model}.joblib"
        joblib.dump(clf, model_path)
        logger.info(f"Model saved to {model_path.resolve()}")

        proba = clf.predict_proba(X_test)[:, 1]
        acc, auc, ap = compute_metrics(y_test, proba)

    # ============================================================
    # Branch B: FT-Transformer (needs X_num + X_cat)
    # ============================================================
    else:
        # Determinism
        np.random.seed(args.random_state)
        torch.manual_seed(args.random_state)
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.random_state)

        # Numeric preprocessing: median + scaler
        if num_cols:
            num_imputer = SimpleImputer(strategy="median")
            num_scaler = StandardScaler()
            Xn_train = num_scaler.fit_transform(num_imputer.fit_transform(X_train[num_cols]))
            Xn_test = num_scaler.transform(num_imputer.transform(X_test[num_cols]))
        else:
            num_imputer = None
            num_scaler = None
            Xn_train = np.zeros((len(X_train), 0), dtype=np.float32)
            Xn_test = np.zeros((len(X_test), 0), dtype=np.float32)

        # Categorical preprocessing: most_frequent + ordinal encoding
        if cat_cols:
            cat_imputer = SimpleImputer(strategy="most_frequent")
            cat_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )

            Xc_train_raw = cat_imputer.fit_transform(X_train[cat_cols])
            Xc_train = cat_encoder.fit_transform(Xc_train_raw)

            Xc_test_raw = cat_imputer.transform(X_test[cat_cols])
            Xc_test = cat_encoder.transform(Xc_test_raw)

            # shift unknown_value=-1 -> 0, and shift all known categories by +1
            Xc_train = (Xc_train.astype(np.int64) + 1)
            Xc_test = (Xc_test.astype(np.int64) + 1)
            Xc_test[Xc_test < 0] = 0

            # cardinalities: max_id + 1 per column
            cat_cardinalities = [(int(Xc_train[:, j].max()) + 1) for j in range(Xc_train.shape[1])]
        else:
            cat_imputer = None
            cat_encoder = None
            Xc_train = np.zeros((len(X_train), 0), dtype=np.int64)
            Xc_test = np.zeros((len(X_test), 0), dtype=np.int64)
            cat_cardinalities = []

        cfg_ftt = FTTransformerConfig(
            device=args.device,
            epochs=30,
            patience=5,
            batch_size=512,
            lr=1e-3,
            weight_decay=1e-5,
        )

        ftt = FTTransformerClassifier(
            n_num=Xn_train.shape[1],
            cat_cardinalities=cat_cardinalities,
            cfg=cfg_ftt,
        )

        logger.info("Training started (FTT)")
        t0 = time.time()
        ftt.fit(Xn_train.astype(np.float32), Xc_train.astype(np.int64), y_train.astype(np.int64))
        train_time = time.time() - t0
        logger.info(f"Training finished in {format_duration(train_time)}")

        # Save: weights + preprocess bundle
        weights_path = models_dir / f"{dataset_name}_ftt.pt"
        preprocess_path = models_dir / f"{dataset_name}_ftt_preprocess.joblib"

        torch.save(
            {
                "state_dict": ftt.model.state_dict(),
                "n_num": int(Xn_train.shape[1]),
                "cat_cardinalities": cat_cardinalities,
                "ftt_config": cfg_ftt.__dict__,
            },
            weights_path,
        )

        joblib.dump(
            {
                "num_cols": num_cols,
                "cat_cols": cat_cols,
                "num_imputer": num_imputer,
                "num_scaler": num_scaler,
                "cat_imputer": cat_imputer,
                "cat_encoder": cat_encoder,
            },
            preprocess_path,
        )

        model_path = weights_path  # for logging in CSV
        logger.info(f"FTT weights saved to {weights_path.resolve()}")
        logger.info(f"FTT preprocess saved to {preprocess_path.resolve()}")

        proba = ftt.predict_proba(Xn_test.astype(np.float32), Xc_test.astype(np.int64))[:, 1]
        acc, auc, ap = compute_metrics(y_test, proba)

    # Log baseline metrics
    logger.info(f"Accuracy: {acc:.4f}")
    logger.info(f"ROC-AUC:  {auc:.4f}")
    logger.info(f"PR-AUC:   {ap:.4f}")

    append_results_csv(
        Path(args.table_dir_results),
        args.table_results,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset_name,
            "model": args.model,
            "accuracy": acc,
            "roc_auc": auc,
            "pr_auc": ap,
            "train_time_sec": train_time,
            "train_time_hms": format_duration(train_time),
            "model_path": str(model_path),
            "random_state": args.random_state,
            "config_hash": cfg_hash,
        },
    )

    logger.info("Baseline training completed successfully")


if __name__ == "__main__":
    main()
# Robustness of Tabular Machine Learning Models to Data Corruptions

This repository contains the complete experimental codebase accompanying the paper:

**Robustness of Tabular Machine Learning Models to Data Corruptions**

The goal of this project is to provide a **reproducible framework** for evaluating the robustness of tabular machine learning models under controlled **test-time data corruptions**, following a strict and transparent experimental protocol.


## 📌 Overview

Machine learning models operating on tabular data frequently encounter deviations from the independent and identically distributed (IID) assumption at inference time. These deviations may arise due to missing values, noisy measurements, outliers, distribution shifts, or mislabeled samples.

This repository implements a **corruption-based robustness evaluation pipeline** that:

* isolates **test-time robustness** (training data remain uncorrupted),
* applies **one corruption at a time** with increasing severity,
* enforces **paired randomness** for fair comparison across models,
* reports **multiple evaluation metrics** to capture complementary failure modes.

---

## 🧪 Datasets

The experiments are conducted on three widely used tabular classification datasets:

* **Adult Census Income**
* **HELOC**
* **Bank Marketing (Deposit)**

Datasets include both mixed-type and predominantly numerical features and represent diverse real-world decision-making scenarios.

> ⚠️ Due to licensing constraints, datasets are not included and must be obtained from their original sources.

---

## 🤖 Models Evaluated

The following standard supervised learning models are evaluated:

* Logistic Regression (LR)
* Decision Tree (DT)
* Random Forest (RF)
* Gradient Boosting (GB)
* XGBoost (XGB)
* LightGBM (LGBM)
* Feature Tokenizer Transform (FT-Transformer, FTT): 

These models span key inductive biases relevant to tabular data, including linear vs. nonlinear decision functions and single models vs. ensembles.

---

## 🧨 Corruption Types

The framework supports seven corruption mechanisms applied **exclusively at test time**:

1. Missingness
2. Value noise
3. Category swaps
4. Label flipping
5. Feature masking
6. Outlier injection
7. Distribution shifts

Each corruption is evaluated across a **monotonic severity grid** from no corruption to maximal corruption.

---

## 📊 Evaluation Metrics

Model performance is assessed using:

* **Accuracy**
* **ROC-AUC**
* **PR-AUC**

These metrics are reported across corruption types and severity levels to capture different robustness failure modes.

---

## 🔁 Reproducibility Protocol

To ensure fair and reproducible evaluation, the following protocol is enforced:

* Fixed train/test split per dataset
* Deterministic model training (where supported)
* Multiple corruption runs with different random seeds
* Paired corruption seeds across models
* Fixed preprocessing fitted on clean training data only

All experiments are executed via script-based pipelines with detailed logging of configurations, seeds, and execution metadata.

---

## 📁 Repository Structure

```
.
├── data/                  # Dataset placeholders (not included)
├── src/                   # Core implementation (models, corruptions, utilities)
├── configs/               # YAML configuration files
├── scripts/               # Shell scripts for running experiments
├── results/               # Generated metrics, tables, and figures
├── supplementary/         # Additional figures and analyses
└── README.md
```

---

## 🚀 Running Experiments

Detailed instructions for reproducing the experiments, including environment setup and execution scripts, are provided in the repository documentation.

---

## 📄 Citation

If you use this code or build upon this work, please cite the corresponding paper.

---

## 📬 Contact

For questions or issues related to this repository, please open an issue or contact the author.

---

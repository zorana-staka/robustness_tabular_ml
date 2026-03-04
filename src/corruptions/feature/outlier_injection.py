from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.base import BaseCorruption


class OutlierInjectionCorruption(BaseCorruption):
    """
    Inject extreme numeric outliers.

    Semantics:
    - severity = fraction of numeric cells replaced by outliers
    - outliers are drawn as: mean ± k * std
    - k is fixed (strong outliers), severity controls frequency
    - categorical columns are untouched
    """

    OUTLIER_SCALE = 6.0  # strong but finite outliers

    @property
    def name(self) -> str:
        return "outlier_injection"

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.severity == 0.0:
            return X.copy()

        X_corr = X.copy()

        num_cols = X_corr.select_dtypes(include=[np.number]).columns
        if len(num_cols) == 0:
            return X_corr

        n_rows = len(X_corr)
        n_num_cols = len(num_cols)
        n_cells = n_rows * n_num_cols
        n_outliers = int(self.severity * n_cells)

        if n_outliers == 0:
            return X_corr

        flat_indices = self.rng.choice(
            n_cells,
            size=n_outliers,
            replace=False,
        )

        rows = flat_indices // n_num_cols
        cols = flat_indices % n_num_cols

        for r, c in zip(rows, cols):
            col = num_cols[c]
            X_corr[col] = X_corr[col].astype(float)
            values = X_corr[col].to_numpy()

            mean = np.nanmean(values)
            std = np.nanstd(values)
            if std == 0 or np.isnan(std):
                continue

            sign = self.rng.choice([-1, 1])
            X_corr.iloc[r, X_corr.columns.get_loc(col)] = (
                mean + sign * self.OUTLIER_SCALE * std
            )

        return X_corr

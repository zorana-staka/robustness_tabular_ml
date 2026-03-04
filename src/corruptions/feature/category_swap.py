from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.base import BaseCorruption


class CategorySwapCorruption(BaseCorruption):
    """
    Randomly swap categorical values.

    Semantics:
    - severity = fraction of categorical cells to be swapped
    - only object / category dtype columns are affected
    - swaps are between existing categories (no new categories introduced)
    - numeric columns are untouched
    """

    @property
    def name(self) -> str:
        return "category_swap"

    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.severity == 0.0:
            return X.copy()

        X_corr = X.copy()

        cat_cols = X_corr.select_dtypes(include=["object", "category"]).columns
        if len(cat_cols) == 0:
            return X_corr

        n_rows = len(X_corr)
        n_cat_cols = len(cat_cols)
        n_cells = n_rows * n_cat_cols
        n_swaps = int(self.severity * n_cells)

        if n_swaps == 0:
            return X_corr

        flat_indices = self.rng.choice(
            n_cells,
            size=n_swaps,
            replace=False,
        )

        rows = flat_indices // n_cat_cols
        cols = flat_indices % n_cat_cols

        for r, c in zip(rows, cols):
            col = cat_cols[c]
            categories = X_corr[col].dropna().unique()

            if len(categories) < 2:
                continue

            current = X_corr.iloc[r, X_corr.columns.get_loc(col)]
            alternatives = categories[categories != current]

            if len(alternatives) == 0:
                continue

            X_corr.iloc[r, X_corr.columns.get_loc(col)] = self.rng.choice(alternatives)

        return X_corr

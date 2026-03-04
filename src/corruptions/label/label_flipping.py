from __future__ import annotations

# Third-party
import numpy as np
import pandas as pd

# Local
from src.corruptions.base import BaseCorruption


class LabelFlippingCorruption(BaseCorruption):
    """
    Randomly flip labels.

    Semantics:
    - severity = fraction of labels to flip
    - supports binary and multiclass labels
    - flipping always changes the label (no-op flips forbidden)
    - features X are never touched
    """

    @property
    def name(self) -> str:
        return "label_flipping"

    def apply(self, y: pd.Series | np.ndarray) -> pd.Series:
        if self.severity == 0.0:
            return pd.Series(y).copy()

        y_corr = pd.Series(y).copy()

        classes = y_corr.unique()
        if len(classes) < 2:
            raise ValueError("Label flipping requires at least two classes")

        n = len(y_corr)
        n_flip = int(self.severity * n)
        if n_flip == 0:
            return y_corr

        flip_idx = self.rng.choice(
            n,
            size=n_flip,
            replace=False,
        )

        for i in flip_idx:
            current = y_corr.iloc[i]
            alternatives = classes[classes != current]
            y_corr.iloc[i] = self.rng.choice(alternatives)

        return y_corr

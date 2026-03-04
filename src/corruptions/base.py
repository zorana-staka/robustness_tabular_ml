from __future__ import annotations

# Standard library
from abc import ABC, abstractmethod
from typing import Optional

# Third-party
import numpy as np
import pandas as pd


class BaseCorruption(ABC):
    """
    Abstract base class for all data corruptions.

    Design principles:
    - Corruptions operate on FEATURES ONLY (X), never on labels
    - Corruptions are applied ONLY to test data
    - Corruptions are deterministic given (severity, random_state)
    """

    def __init__(
        self,
        severity: float,
        random_state: Optional[int] = None,
    ):
        """
        Parameters
        ----------
        severity : float
            Corruption intensity in [0, 1].
            Interpretation depends on corruption type.
        random_state : int or None
            Random seed for reproducibility.
        """
        if not (0.0 <= severity <= 1.0):
            raise ValueError("severity must be in [0, 1]")

        self.severity = severity
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Unique corruption name (e.g. 'missingness', 'noise').
        Used for logging and file naming.
        """
        pass

    @abstractmethod
    def apply(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply corruption to a feature matrix.

        Parameters
        ----------
        X : pd.DataFrame
            Clean test features.

        Returns
        -------
        X_corrupted : pd.DataFrame
            Corrupted copy of X.
        """
        pass

    def __call__(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Callable interface.
        """
        return self.apply(X)

    def describe(self) -> dict:
        """
        Metadata describing this corruption instance.
        Useful for logging and result tables.
        """
        return {
            "corruption": self.name,
            "severity": self.severity,
            "random_state": self.random_state,
        }

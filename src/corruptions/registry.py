# Local
from src.corruptions.feature.missingness import MissingnessCorruption
from src.corruptions.feature.value_noise import ValueNoiseCorruption
from src.corruptions.feature.outlier_injection import OutlierInjectionCorruption
from src.corruptions.feature.feature_masking import FeatureMaskingCorruption
from src.corruptions.feature.category_swap import CategorySwapCorruption
from src.corruptions.feature.distribution_shift import DistributionShiftCorruption
from src.corruptions.label.label_flipping import LabelFlippingCorruption


SEEDS = [42, 137, 1729, 31415, 65537]


CORRUPTION_REGISTRY = {
    # ---------------- FEATURE ----------------
    "missingness": {
        "class": MissingnessCorruption,
        "type": "feature",
        "severities": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    },
    "value_noise": {
        "class": ValueNoiseCorruption,
        "type": "feature",
        "severities": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5],
    },
    "outlier_injection": {
        "class": OutlierInjectionCorruption,
        "type": "feature",
        "severities": [0.0, 0.01, 0.05, 0.1],
    },
    "feature_masking": {
        "class": FeatureMaskingCorruption,
        "type": "feature",
        "severities": [0.0, 0.1, 0.2, 0.3, 0.5],
    },
    "category_swap": {
        "class": CategorySwapCorruption,
        "type": "feature",
        "severities": [0.0, 0.1, 0.2, 0.3],
    },
    "distribution_shift": {
        "class": DistributionShiftCorruption,
        "type": "feature",
        "severities": [0.0, 0.2, 0.4, 0.6, 0.8],
    },

    # ---------------- LABEL ----------------
    "label_flipping": {
        "class": LabelFlippingCorruption,
        "type": "label",
        "severities": [0.0, 0.05, 0.1, 0.2, 0.3],
    },
}


FEATURE_CORRUPTIONS = [
    k for k, v in CORRUPTION_REGISTRY.items()
    if v["type"] == "feature"
]

LABEL_CORRUPTIONS = [
    k for k, v in CORRUPTION_REGISTRY.items()
    if v["type"] == "label"
]

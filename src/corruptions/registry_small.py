# Local
from src.corruptions.feature.missingness import MissingnessCorruption
from src.corruptions.feature.value_noise import ValueNoiseCorruption
from src.corruptions.feature.outlier_injection import OutlierInjectionCorruption
from src.corruptions.feature.feature_masking import FeatureMaskingCorruption
from src.corruptions.feature.category_swap import CategorySwapCorruption
from src.corruptions.feature.distribution_shift import DistributionShiftCorruption
from src.corruptions.label.label_flipping import LabelFlippingCorruption


SEEDS = [42, 137]


CORRUPTION_REGISTRY = {
    # ---------------- FEATURE ----------------
    "missingness": {
        "class": MissingnessCorruption,
        "type": "feature",
        "severities": [0.0, 0.3],
    },
    "value_noise": {
        "class": ValueNoiseCorruption,
        "type": "feature",
        "severities": [0.0, 0.2],
    },
    "outlier_injection": {
        "class": OutlierInjectionCorruption,
        "type": "feature",
        "severities": [0.0, 0.05],
    },
    "feature_masking": {
        "class": FeatureMaskingCorruption,
        "type": "feature",
        "severities": [0.0, 0.2],
    },
    "category_swap": {
        "class": CategorySwapCorruption,
        "type": "feature",
        "severities": [0.0, 0.2],
    },
    "distribution_shift": {
        "class": DistributionShiftCorruption,
        "type": "feature",
        "severities": [0.0, 0.4],
    },

    # ---------------- LABEL ----------------
    "label_flipping": {
        "class": LabelFlippingCorruption,
        "type": "label",
        "severities": [0.0, 0.2],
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

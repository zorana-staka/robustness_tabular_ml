# Local
from src.corruptions.registry import (
    CORRUPTION_REGISTRY,
    FEATURE_CORRUPTIONS,
    LABEL_CORRUPTIONS,
    SEEDS,
)

# -------------------------------------------------
# Feature corruptions
# -------------------------------------------------
for name in FEATURE_CORRUPTIONS:
    severities = CORRUPTION_REGISTRY[name]["severities"]
    sev_str = ",".join(str(s) for s in severities)
    print(f"FEATURE|{name}:{sev_str}")

# -------------------------------------------------
# Label corruptions
# -------------------------------------------------
for name in LABEL_CORRUPTIONS:
    severities = CORRUPTION_REGISTRY[name]["severities"]
    sev_str = ",".join(str(s) for s in severities)
    print(f"LABEL|{name}:{sev_str}")

# -------------------------------------------------
# Seeds
# -------------------------------------------------
print("SEEDS|" + ",".join(str(s) for s in SEEDS))

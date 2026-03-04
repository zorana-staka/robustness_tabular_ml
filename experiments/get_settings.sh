#!/usr/bin/env bash
set -euo pipefail

KEY="$1"

python - <<EOF
from src.utils import load_settings

def walk(d, key):
    for part in key.split("."):
        d = d[part]
    return d

value = walk(load_settings(), "$KEY")

if isinstance(value, list):
    for v in value:
        print(v)
else:
    print(value)
EOF

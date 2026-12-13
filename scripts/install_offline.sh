#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
python -m pip install --no-index --find-links="$ROOT_DIR/wheels" -r "$ROOT_DIR/requirements.lock"
echo "SkyGuard AI dependencies installed offline from wheels/."

"""Build-time pre-warm script: caches fitted detector and seeds baseline DB for fast cloud boot."""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    from skyguard.api import build_default_service

    service = build_default_service(ROOT)
    print(f"Pre-warmed SkyGuard AI model cache & DB ({len(service.repository.list_stations())} stations).")


if __name__ == "__main__":
    main()

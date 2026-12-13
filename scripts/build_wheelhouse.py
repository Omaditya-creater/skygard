"""Generate requirements.lock and pack local PEP 427 wheels from installed packages for offline CI/testing."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata as md
import io
import re
import zipfile
from pathlib import Path

ROOT_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "shap",
    "plotly",
    "meteostat",
    "pytest",
    "ruff",
    "mypy",
)


def resolve_closure(roots: tuple[str, ...]) -> list[md.Distribution]:
    """Return sorted list of installed distributions forming the dependency closure."""
    seen: dict[str, md.Distribution] = {}
    queue = list(roots)
    while queue:
        name = queue.pop(0)
        norm = re.sub(r"[-_.]+", "-", name).lower()
        if norm in seen:
            continue
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        seen[norm] = dist
        for req in dist.requires or []:
            if "extra ==" in req:
                continue
            dep = re.split(r"[ ;<>=!~\[]", req)[0].strip()
            if dep:
                queue.append(dep)
    return [seen[k] for k in sorted(seen)]


def write_requirements_lock(dists: list[md.Distribution], output_path: Path) -> None:
    """Write pinned requirements.lock for reproducible online and offline installs."""
    lines = [
        "# SkyGuard AI Pinned Dependency Lockfile",
        "# Online install:  pip install -r requirements.lock",
        "# Offline install: pip install --no-index --find-links=wheels -r requirements.lock",
        "",
    ]
    for dist in dists:
        lines.append(f"{dist.metadata['Name']}=={dist.version}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _wheel_filename(dist: md.Distribution) -> str:
    name_norm = re.sub(r"[-_.]+", "_", dist.metadata["Name"])
    ver = dist.version.replace("-", "_")
    wheel_meta = dist.read_text("WHEEL") or ""
    tags = [ln.split(":", 1)[1].strip() for ln in wheel_meta.splitlines() if ln.startswith("Tag:")]
    if not tags:
        return f"{name_norm}-{ver}-py3-none-any.whl"
    py_tags = sorted({t.split("-")[0] for t in tags})
    abi_tags = sorted({t.split("-")[1] for t in tags})
    plat_tags = sorted({t.split("-")[2] for t in tags})
    return f"{name_norm}-{ver}-{'.'.join(py_tags)}-{'.'.join(abi_tags)}-{'.'.join(plat_tags)}.whl"


def _sha256_b64(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def pack_wheel(dist: md.Distribution, wheels_dir: Path) -> Path:
    """Pack an installed site-packages distribution into a valid PEP 427 .whl file."""
    wheels_dir.mkdir(parents=True, exist_ok=True)
    name_norm = re.sub(r"[-_.]+", "_", dist.metadata["Name"])
    ver = dist.version.replace("-", "_")
    data_dir = f"{name_norm}-{ver}.data"
    actual_dist_info = next(
        (
            f.as_posix().split("/")[0]
            for f in (dist.files or [])
            if f.as_posix().split("/")[0].endswith(".dist-info")
        ),
        f"{name_norm}-{ver}.dist-info",
    )
    whl_path = wheels_dir / _wheel_filename(dist)
    if whl_path.exists() and whl_path.stat().st_size > 0:
        return whl_path

    has_entry_points = dist.read_text("entry_points.txt") is not None
    record_rows: list[tuple[str, str, str]] = []
    seen_arcnames: set[str] = set()

    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for pkg_file in dist.files or []:
            rel_posix = pkg_file.as_posix()
            # Skip compiled bytecode caches and installer metadata that pip recreates
            if "__pycache__" in rel_posix or rel_posix.endswith(".pyc"):
                continue
            if rel_posix.endswith(("/RECORD", "/INSTALLER", "/REQUESTED", "/direct_url.json")):
                continue

            src = Path(pkg_file.locate())
            if not src.exists() or src.is_dir():
                continue

            if rel_posix.startswith("../../Scripts/"):
                # Pip auto-generates entry-point wrappers; keep native binaries (like ruff.exe) in .data/scripts/
                if has_entry_points and rel_posix.endswith(".exe"):
                    continue
                arcname = f"{data_dir}/scripts/{rel_posix.removeprefix('../../Scripts/')}"
            elif rel_posix.startswith("../../"):
                arcname = f"{data_dir}/data/{rel_posix.removeprefix('../../')}"
            elif rel_posix.startswith("../"):
                continue
            else:
                arcname = rel_posix

            if arcname in seen_arcnames:
                continue
            seen_arcnames.add(arcname)

            raw = src.read_bytes()
            zf.writestr(arcname, raw)
            record_rows.append((arcname, _sha256_b64(raw), str(len(raw))))

        # Write PEP 427 RECORD as the final entry
        rec_buf = io.StringIO()
        writer = csv.writer(rec_buf, lineterminator="\n")
        for row in record_rows:
            writer.writerow(row)
        record_arcname = f"{actual_dist_info}/RECORD"
        writer.writerow((record_arcname, "", ""))
        zf.writestr(record_arcname, rec_buf.getvalue().encode("utf-8"))

    return whl_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dists = resolve_closure(ROOT_PACKAGES)
    lock_path = root / "requirements.lock"
    write_requirements_lock(dists, lock_path)
    print(f"Wrote {lock_path} ({len(dists)} pinned packages)")

    wheels_dir = root / "wheels"
    total_bytes = 0
    for dist in dists:
        whl = pack_wheel(dist, wheels_dir)
        total_bytes += whl.stat().st_size
    print(f"Packed {len(dists)} wheels into {wheels_dir} ({total_bytes / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

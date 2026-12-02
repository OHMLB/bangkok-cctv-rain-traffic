"""Central paths and constants for the Bangkok CCTV project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
IMAGES = DATA / "images" / "cctv_images"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
MODELS = ROOT / "models"
LABELS = ROOT / "labels"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

CAMERA_CSV = RAW / "cctv_info.csv"
DB_PATH = PROCESSED / "cctv.duckdb"

TZ = "Asia/Bangkok"
START_DATE = "2026-08-25"
END_DATE = "2026-08-31"
SLOT_MIN = 10  # images are scraped every ~10 minutes

# Bangkok city centre reference point (Siam / Pathum Wan) used for inbound/outbound
CENTER_LAT, CENTER_LON = 13.7465, 100.5348

# Quality thresholds
BLANK_MAX_BYTES = 8000      # placeholder white frames are ~1.4 KB
BLANK_MAX_STD = 4.0         # near-uniform image
FROZEN_MAX_MAD = 0.8        # mean abs diff (0-255) on 64x64 gray vs previous frame

for p in (INTERIM, PROCESSED, EXTERNAL, MODELS, LABELS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)


def link(dst: Path, target: Path) -> None:
    """relative symlink, so the repo still works after it is cloned to another folder / machine"""
    dst.symlink_to(os.path.relpath(Path(target).resolve(), Path(dst).parent))


def make_portable() -> None:
    """after a clone: turn absolute symlinks under labels/ into relative ones and point every
    labels/*/data.yaml at its own folder (Ultralytics needs an absolute `path:`)"""
    for f in LABELS.rglob("*"):
        if f.is_symlink() and os.path.isabs(os.readlink(f)):
            tgt = Path(os.readlink(f))
            if not tgt.exists():   # absolute path from another machine: re-anchor at labels/
                parts = tgt.parts
                tgt = LABELS.joinpath(*parts[parts.index("labels") + 1:]) if "labels" in parts else tgt
            f.unlink(); link(f, tgt)
    for y in LABELS.glob("*/data.yaml"):
        lines = y.read_text().splitlines()
        y.write_text("\n".join([f"path: {y.parent}"] + [l for l in lines if not l.startswith("path:")]) + "\n")


if __name__ == "__main__":
    make_portable()
    print("[config] symlinks + data.yaml paths fixed for", ROOT)

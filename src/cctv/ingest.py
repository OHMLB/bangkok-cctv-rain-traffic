"""Step 1 (Data Engineering): build an image index and run quality checks.

Output: data/interim/images.parquet with one row per image:
camera_id, ts (filename time, Asia/Bangkok), slot (10-min bucket), path, bytes,
brightness, contrast, blur, mad_prev, is_blank, is_frozen, is_dup_slot, is_valid
"""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from .config import (BLANK_MAX_BYTES, BLANK_MAX_STD, FROZEN_MAX_MAD, IMAGES,
                     INTERIM, SLOT_MIN)

NAME_RE = re.compile(r"^(\d+)_.*_(\d{8})_(\d{6})\.jpg$")


def list_images() -> pd.DataFrame:
    rows = []
    for cam_dir in sorted(IMAGES.iterdir()):
        if not cam_dir.is_dir():
            continue
        for f in cam_dir.iterdir():
            m = NAME_RE.match(f.name)
            if not m:
                continue
            rows.append((int(m[1]), pd.Timestamp(m[2] + m[3]), str(f), f.stat().st_size))
    df = pd.DataFrame(rows, columns=["camera_id", "ts", "path", "bytes"])
    return df.sort_values(["camera_id", "ts"]).reset_index(drop=True)


def _features(path: str):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return (np.nan, np.nan, np.nan, None)
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    return (float(img.mean()), float(img.std()),
            float(cv2.Laplacian(img, cv2.CV_64F).var()), small.astype(np.uint8).tobytes())


def compute_quality(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    with ProcessPoolExecutor(workers) as ex:
        feats = list(ex.map(_features, df["path"], chunksize=256))
    df = df.copy()
    df["brightness"] = [f[0] for f in feats]
    df["contrast"] = [f[1] for f in feats]
    df["blur"] = [f[2] for f in feats]
    thumbs = [f[3] for f in feats]

    # mean-abs-diff vs previous frame of same camera -> frozen-frame detection
    mad = np.full(len(df), np.nan)
    prev_cam, prev = None, None
    for i, (cam, t) in enumerate(zip(df["camera_id"], thumbs)):
        cur = None if t is None else np.frombuffer(t, np.uint8).astype(np.int16)
        if cam == prev_cam and cur is not None and prev is not None:
            mad[i] = float(np.abs(cur - prev).mean())
        prev_cam, prev = cam, cur
    df["mad_prev"] = mad

    df["is_blank"] = (df["bytes"] < BLANK_MAX_BYTES) | (df["contrast"] < BLANK_MAX_STD) | df["contrast"].isna()
    df["is_frozen"] = (df["mad_prev"] < FROZEN_MAX_MAD) & ~df["is_blank"]
    df["slot"] = df["ts"].dt.floor(f"{SLOT_MIN}min")
    df["is_dup_slot"] = df.duplicated(["camera_id", "slot"], keep="first")
    df["is_valid"] = ~(df["is_blank"] | df["is_frozen"] | df["is_dup_slot"])
    return df


def run() -> pd.DataFrame:
    df = compute_quality(list_images())
    out = INTERIM / "images.parquet"
    df.to_parquet(out, index=False)
    print(f"[ingest] {len(df)} images -> {out}")
    print(df[["is_blank", "is_frozen", "is_dup_slot", "is_valid"]].sum().to_string())
    return df


if __name__ == "__main__":
    run()

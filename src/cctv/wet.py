"""Model B: wet-road classifier (topic 13 "CCTV as a rain sensor").

1. embed every valid image with an ImageNet-pretrained backbone (frozen)
2. train a logistic-regression head on our own hand labels (labels/wet_labels.txt)
3. evaluate with GroupKFold by camera (no camera appears in both train and test)
4. predict p_wet for all 60k images -> data/interim/wet_pred.parquet
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import INTERIM, LABELS, MODELS, REPORTS

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
EMB_PATH = INTERIM / "embeddings_resnet50.npy"


def _backbone():
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    m = torchvision.models.resnet50(weights=w)
    m.fc = torch.nn.Identity()
    return m.eval().to(DEVICE), w.transforms()


class _DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = list(paths), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def embed_all(images: pd.DataFrame) -> np.ndarray:
    if EMB_PATH.exists():
        emb = np.load(EMB_PATH)
        if len(emb) == len(images):
            return emb
    model, tf = _backbone()
    dl = torch.utils.data.DataLoader(_DS(images.path, tf), batch_size=128, num_workers=6)
    out = []
    for i, x in enumerate(dl):
        out.append(model(x.to(DEVICE)).float().cpu().numpy())
        if i % 50 == 0:
            print(f"[wet] embedded {i * 128}/{len(images)}")
    emb = np.concatenate(out).astype(np.float16)
    np.save(EMB_PATH, emb)
    return emb


def load_labels() -> pd.DataFrame:
    """Round 1 = stratified sample; round 2 = active sampling (dry nights + rainy days).
    Label 9 = unsure / unusable -> excluded."""
    parts = []
    for lab_f, sample_f in (("wet_labels.txt", "wet_sample.csv"), ("wet_labels2.txt", "wet_sample2.csv")):
        if not (LABELS / lab_f).exists():
            continue
        lab = pd.read_csv(LABELS / lab_f, sep=r"\s+", comment="#", names=["lid", "label"])
        parts.append(pd.read_csv(LABELS / sample_f)[["lid", "camera_id", "ts", "path"]].merge(lab, on="lid"))
    df = pd.concat(parts, ignore_index=True)
    return df[df.label.isin([0, 1])]


REF_DAY = 26  # driest day (city total ~2 mm): per-camera "dry reference" appearance


def dry_reference_features(images: pd.DataFrame, emb: np.ndarray) -> np.ndarray:
    """emb minus the camera's mean embedding at the same hour on the dry reference day.
    Highlights *change* in road appearance (wetness) instead of scene identity."""
    hour = images.ts.dt.hour.values
    ref = images[images.ts.dt.day == REF_DAY]
    by_cam_hour = {k: emb[ref.index[v]].mean(0) for k, v in ref.groupby([ref.camera_id, ref.ts.dt.hour]).indices.items()}
    by_cam = {k: emb[ref.index[v]].mean(0) for k, v in ref.groupby("camera_id").indices.items()}
    diff = np.empty_like(emb)
    for i, (c, h) in enumerate(zip(images.camera_id.values, hour)):
        diff[i] = emb[i] - by_cam_hour.get((c, h), by_cam.get(c, emb[i]))
    return np.hstack([emb, diff])


def run() -> pd.DataFrame:
    images = pd.read_parquet(INTERIM / "images.parquet")
    images = images[images.is_valid].reset_index(drop=True)
    feats = dry_reference_features(images, embed_all(images).astype(np.float32))
    idx = pd.Series(range(len(images)), index=images.path)

    lab = load_labels()
    lab = lab[lab.path.isin(idx.index) & (pd.to_datetime(lab.ts).dt.day != REF_DAY)]  # no leakage from ref day
    X, y, g = feats[idx[lab.path].values], lab.label.values, lab.camera_id.values
    night = (pd.to_datetime(lab.ts).dt.hour >= 19).values

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        clf.fit(X[tr], y[tr]); oof[te] = clf.predict_proba(X[te])[:, 1]
    pred = (oof >= 0.5).astype(int)
    metrics = dict(n=int(len(y)), n_wet=int(y.sum()), cameras=int(len(set(g))),
                   f1=float(f1_score(y, pred)), auc=float(roc_auc_score(y, oof)), acc=float((pred == y).mean()),
                   f1_day=float(f1_score(y[~night], pred[~night])), auc_day=float(roc_auc_score(y[~night], oof[~night])),
                   f1_night=float(f1_score(y[night], pred[night])), auc_night=float(roc_auc_score(y[night], oof[night])),
                   note="GroupKFold(5) by camera; features = ResNet50 embedding + difference vs dry-reference day")
    print("[wet] GroupKFold-by-camera:", json.dumps(metrics, indent=1))
    print(classification_report(y, pred, target_names=["dry", "wet"]))
    (REPORTS / "wet_classifier_metrics.json").write_text(json.dumps(metrics, indent=1))

    clf.fit(X, y)
    joblib.dump(clf, MODELS / "wet_logreg.joblib")
    images["p_wet"] = clf.predict_proba(feats)[:, 1]
    mins = images.ts.dt.hour * 60 + images.ts.dt.minute
    images["daylight"] = (mins >= 6 * 60 + 30) & (mins <= 18 * 60 + 15)   # civil daylight, see sun.parquet
    out = images[["camera_id", "ts", "slot", "path", "p_wet", "daylight"]]
    out.to_parquet(INTERIM / "wet_pred.parquet", index=False)
    print(f"[wet] predicted {len(out)} images, mean p_wet day={out[out.daylight].p_wet.mean():.3f}")
    return out


if __name__ == "__main__":
    run()

"""Re-classify teacher 'truck' boxes (79% are Thai pickups/vans) with a crop classifier trained on our own crop labels
(labels/truck_crops/labels.txt: c=car, T=truck, B=bus, x=not a vehicle). Writes labels/vehicles_v2/truck_reclass.parquet
then rewrites the v2 YOLO label files. Feature = frozen ResNet50 embedding of the crop + box geometry."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import LABELS, REPORTS
from .detect import DS2, write_v2_labels

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MAP = {"c": 0, "B": 2, "T": 3, "x": -1}   # -1 = drop box


@torch.no_grad()
def embed(df: pd.DataFrame) -> np.ndarray:
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    m = torchvision.models.resnet50(weights=w); m.fc = torch.nn.Identity(); m = m.eval().to(DEV)
    tf = w.transforms(); out = []
    for i in range(0, len(df), 64):
        xs = []
        for r in df.iloc[i:i + 64].itertuples():
            im = Image.open(r.path).convert("RGB"); w_, h_ = r.x2 - r.x1, r.y2 - r.y1
            xs.append(tf(im.crop((max(0, r.x1 - .1 * w_), max(0, r.y1 - .1 * h_), min(im.width, r.x2 + .1 * w_), min(im.height, r.y2 + .1 * h_)))))
        out.append(m(torch.stack(xs).to(DEV)).cpu().numpy())
    e = np.concatenate(out)
    geo = np.c_[np.log((df.x2 - df.x1) * (df.y2 - df.y1) + 1), (df.y2 - df.y1) / (df.x2 - df.x1 + 1e-6), df.y2 / df.H]
    return np.hstack([e, geo])


def run() -> dict:
    boxes = pd.read_parquet(DS2 / "boxes_raw.parquet")
    trucks = boxes[boxes.cls == 3].reset_index(drop=True)
    crops = pd.read_csv(LABELS / "truck_crops" / "crops.csv")
    lab = pd.read_csv(LABELS / "truck_crops" / "labels.txt", sep=" ", comment="#", names=["cid", "lab"])
    tr = crops.merge(lab, on="cid")
    Xtr, y = embed(tr), np.asarray(tr.lab.astype(str).tolist())
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"))
    pred = cross_val_predict(clf, Xtr, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    rep = classification_report(y, pred, output_dict=True, zero_division=0)
    print(classification_report(y, pred, zero_division=0))
    clf.fit(Xtr, y)
    p = clf.predict(embed(trucks))
    # hand labels override the classifier for the boxes we looked at
    key = tr.set_index(["stem", "j"]).lab
    p = [key.get((s, j), q) for s, j, q in zip(trucks.stem, trucks.j, p)]
    trucks["new_cls"] = [MAP[v] for v in p]
    trucks[["stem", "j", "new_cls"]].to_parquet(DS2 / "truck_reclass.parquet", index=False)
    write_v2_labels_drop()
    res = dict(cv_report={k: v for k, v in rep.items() if k in ("c", "T", "B", "x", "accuracy", "macro avg")},
               n_hand_labelled=int(len(tr)), n_truck_boxes=int(len(trucks)),
               reclassified=pd.Series(p).value_counts().to_dict())
    (REPORTS / "truck_reclass.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["reclassified"]))
    return res


def write_v2_labels_drop():
    """like detect.write_v2_labels but removes boxes re-classified as 'not a vehicle' (-1)"""
    b = pd.read_parquet(DS2 / "boxes_raw.parquet")
    fx = pd.read_parquet(DS2 / "truck_reclass.parquet")
    b = b.merge(fx, on=["stem", "j"], how="left")
    b = b[b.new_cls.fillna(0) != -1].copy()
    b["cls"] = b.new_cls.fillna(b.cls).astype(int)
    b.drop(columns="new_cls").to_parquet(DS2 / "boxes_final.parquet", index=False)
    for f in (DS2 / "labels").rglob("*.txt"):
        f.unlink()
    for (sp, stem), g in b.groupby(["split", "stem"]):
        (DS2 / "labels" / sp / f"{stem}.txt").write_text("\n".join(
            f"{r.cls} {((r.x1 + r.x2) / 2 / r.W):.5f} {((r.y1 + r.y2) / 2 / r.H):.5f} {((r.x2 - r.x1) / r.W):.5f} {((r.y2 - r.y1) / r.H):.5f}"
            for r in g.itertuples()))
    for sp in ("train", "val"):
        for p in (DS2 / "images" / sp).glob("*.jpg"):
            f = DS2 / "labels" / sp / f"{p.stem}.txt"
            if not f.exists():
                f.write_text("")
    print("[truck_reclass] final class counts:", b.groupby(["split", "cls"]).size().to_dict())


if __name__ == "__main__":
    run()

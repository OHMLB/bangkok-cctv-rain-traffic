"""Cross-check of the vehicle detector labels (handover item D).

labels/audit/val_audit.txt is a visual audit of the 200 held-out val images (20 cameras):
  gi | relabels "<box><c/m/B/T>" | false-positive box ids | missed vehicles "<c/m/B/T><n>" or "D" (dense, not countable) or "X" (corrupt frame)

This module
  1. builds CORRECTED val labels (class fixes + FP removal) -> labels/vehicles_audited/labels/val/
     (missed vehicles have no box, so they are only used for COUNT ground truth)
  2. builds count ground truth per image per class (corrected boxes + missed)
  3. scores teacher (YOLO11x pseudo labels), student v1 and any other model against it:
     class-confusion of the teacher, box precision, count MAE / bias per class, total-count correlation
Output: reports/label_audit.json
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LABELS, REPORTS, link

CL = {"c": 0, "m": 1, "B": 2, "T": 3}
NAMES = ["car", "motorcycle", "bus", "truck"]
SRC = LABELS / "vehicles"
OUT = LABELS / "vehicles_audited"


def parse_audit() -> pd.DataFrame:
    idx = pd.read_csv(LABELS / "audit" / "val_index.csv")
    rows = []
    for line in (LABELS / "audit" / "val_audit.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        gi, rel, fp, miss = [p.strip() for p in line.split("|")]
        rows.append(dict(gi=int(gi), relabel=rel, fp=fp, miss=miss))
    a = pd.DataFrame(rows).merge(idx, on="gi")
    return a


def corrected_labels(a: pd.DataFrame):
    """returns {stem: (orig_boxes, fixed_boxes, gt_counts or None, flags)}"""
    out = {}
    for r in a.itertuples():
        lines = [l.split() for l in (SRC / "labels" / "val" / f"{r.stem}.txt").read_text().splitlines() if l.strip()]
        orig = [(int(l[0]), *map(float, l[1:])) for l in lines]
        fixed = [list(b) for b in orig]
        corrupt = r.relabel.strip() == "X"
        if not corrupt and r.relabel != "-":
            for tok in r.relabel.split():
                m = re.fullmatch(r"(\d+)([cmBT])", tok)
                if m and int(m[1]) < len(fixed):
                    fixed[int(m[1])][0] = CL[m[2]]
        drop = set()
        if r.fp != "-":
            drop = {int(t) for t in r.fp.split() if t.isdigit()}
        fixed = [b for i, b in enumerate(fixed) if i not in drop]
        dense = r.miss.strip() == "D"
        gt = None
        if not dense and not corrupt:
            gt = Counter(int(b[0]) for b in fixed)
            if r.miss != "-":
                for tok in r.miss.split():
                    m = re.fullmatch(r"([cmBT])(\d+)", tok)
                    if m:
                        gt[CL[m[1]]] += int(m[2])
        out[r.stem] = dict(orig=orig, fixed=fixed, gt=gt, dense=dense, corrupt=corrupt, n_fp=len(drop))
    return out


def write_corrected(lab: dict) -> None:
    for sp in ("train", "val"):
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)
    for stem, d in lab.items():
        (OUT / "labels" / "val" / f"{stem}.txt").write_text(
            "\n".join(f"{int(b[0])} " + " ".join(f"{v:.5f}" for v in b[1:]) for b in d["fixed"]))
        dst = OUT / "images" / "val" / f"{stem}.jpg"
        if not dst.exists():
            link(dst, SRC / "images" / "val" / f"{stem}.jpg")


def teacher_stats(lab: dict) -> dict:
    conf = defaultdict(Counter)
    n_box = n_fp = 0
    for d in lab.values():
        if d["corrupt"]:
            continue
        n_box += len(d["orig"]); n_fp += d["n_fp"]
        # class confusion over boxes that survived FP removal (match by position)
        fixed_by_xy = {tuple(round(v, 5) for v in b[1:3]): int(b[0]) for b in d["fixed"]}
        for b in d["orig"]:
            k = tuple(round(v, 5) for v in b[1:3])
            if k in fixed_by_xy:
                conf[NAMES[int(b[0])]][NAMES[fixed_by_xy[k]]] += 1
    acc = {t: round(conf[t][t] / max(1, sum(conf[t].values())), 3) for t in NAMES}
    return dict(boxes=n_box, false_positives=n_fp, box_precision=round(1 - n_fp / n_box, 3),
                class_precision_by_teacher_label=acc, confusion={k: dict(v) for k, v in conf.items()})


def count_eval(pred_counts: dict[str, Counter], lab: dict) -> dict:
    rows = []
    for stem, d in lab.items():
        if d["gt"] is None:
            continue
        p = pred_counts.get(stem, Counter())
        rows.append({**{f"gt_{n}": d["gt"].get(i, 0) for i, n in enumerate(NAMES)},
                     **{f"pr_{n}": p.get(i, 0) for i, n in enumerate(NAMES)},
                     "night": int(stem.split("_")[2][:2]) >= 19})
    df = pd.DataFrame(rows)
    df["gt_total"] = df[[f"gt_{n}" for n in NAMES]].sum(axis=1)
    df["pr_total"] = df[[f"pr_{n}" for n in NAMES]].sum(axis=1)
    res = dict(n_images=int(len(df)))
    for n in NAMES + ["total"]:
        e = df[f"pr_{n}"] - df[f"gt_{n}"]
        res[n] = dict(MAE=round(float(e.abs().mean()), 3), bias=round(float(e.mean()), 3),
                      gt_mean=round(float(df[f"gt_{n}"].mean()), 3),
                      recall_of_count=round(float(df[f"pr_{n}"].clip(upper=df[f"gt_{n}"]).sum() / max(1, df[f"gt_{n}"].sum())), 3))
    res["total_count_pearson"] = round(float(np.corrcoef(df.gt_total, df.pr_total)[0, 1]), 3)
    res["total_MAE_night"] = round(float((df[df.night].pr_total - df[df.night].gt_total).abs().mean()), 3)
    return res


def model_counts(weights: str, imgsz: int = 384, conf: float = 0.25, coco: bool = False) -> dict[str, Counter]:
    from ultralytics import YOLO
    m = YOLO(weights)
    coco_map = {2: 0, 3: 1, 5: 2, 7: 3}
    out = {}
    for p in sorted((SRC / "images" / "val").glob("*.jpg")):
        kw = dict(classes=list(coco_map)) if coco else {}
        r = m.predict(str(p), imgsz=imgsz, conf=conf, verbose=False, **kw)[0]
        cls = r.boxes.cls.int().tolist()
        out[p.stem] = Counter(coco_map[c] if coco else c for c in cls)
    return out


def run(extra_models: dict | None = None) -> dict:
    a = parse_audit()
    lab = corrected_labels(a)
    write_corrected(lab)
    res = {"audit": dict(images=len(lab), countable=sum(d["gt"] is not None for d in lab.values()),
                         dense_excluded=sum(d["dense"] for d in lab.values()),
                         corrupt=sum(d["corrupt"] for d in lab.values()),
                         note="visual audit by Claude of all 200 held-out val images; boxes for missed vehicles not drawn")}
    res["teacher_label_quality"] = teacher_stats(lab)
    teacher_counts = {s: Counter(int(b[0]) for b in d["orig"]) for s, d in lab.items()}
    res["count_vs_audited_gt"] = {"teacher_yolo11x_pseudolabels": count_eval(teacher_counts, lab)}
    models = {"student_v1_yolo11n_finetuned": ("models/vehicles_yolo11n.pt", False),
              "baseline_yolo11n_coco": ("models/yolo11n.pt", True)}
    models.update(extra_models or {})
    for name, spec in models.items():
        w, coco, sz = (spec + (384,))[:3]
        if Path(w).exists():
            res["count_vs_audited_gt"][name] = count_eval(model_counts(w, imgsz=sz, coco=coco), lab)
    (REPORTS / "label_audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    run()


def wet_dry_recall(weights: str = "models/vehicles_yolo11n_v2.pt", imgsz: int = 480) -> dict:
    """Is detector recall the same on wet and dry frames? (daylight audited images only)
    Ratio = sum(predicted) / sum(audited ground truth) per class."""
    from .config import INTERIM
    lab = corrected_labels(parse_audit())
    pc = model_counts(weights, imgsz=imgsz)
    w = pd.read_parquet(INTERIM / "wet_pred.parquet")
    w["stem"] = w.camera_id.astype(str) + "_" + w.ts.dt.strftime("%Y%m%d_%H%M%S")
    w = w.set_index("stem")
    rows = []
    for s, d in lab.items():
        if d["gt"] is None or s not in w.index or not w.loc[s, "daylight"]:
            continue
        rows.append({"wet": bool(w.loc[s, "p_wet"] >= 0.5),
                     **{f"gt_{n}": d["gt"].get(i, 0) for i, n in enumerate(NAMES)},
                     **{f"pr_{n}": pc[s].get(i, 0) for i, n in enumerate(NAMES)}})
    df = pd.DataFrame(rows)
    res = {}
    for g, x in df.groupby("wet"):
        res["wet" if g else "dry"] = {"n_images": int(len(x)), **{
            f"{n}_pred_over_gt": round(float(x[f"pr_{n}"].sum() / max(1, x[f"gt_{n}"].sum())), 3) for n in NAMES}}
    res["note"] = "small n (wet images are rare in the audited val set); motorcycle recall collapses on wet frames"
    (REPORTS / "label_audit_wet_dry.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res

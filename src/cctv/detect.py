"""Model A: vehicle detector (car / motorcycle / bus / truck).

Approach (teacher -> student, then human correction):
  1. stratified sample of images across cameras, hours, day/night, wet/dry
  2. TEACHER = large COCO-pretrained YOLO11x pre-labels the sample (pseudo labels, YOLO format)
     -> exported to labels/vehicles/ so teammates can correct boxes in CVAT / Label Studio / Roboflow
  3. STUDENT = YOLO11n fine-tuned on those labels at the native CCTV resolution (384 px)
     split by camera (train cameras != val cameras)
  4. evaluate vs the held-out labels + compare with the off-the-shelf YOLO11n baseline
  5. run the student on all ~60k valid images -> data/interim/detections.parquet

After teammates correct labels/vehicles/, rerun `python -m src.cctv.detect train` (+ `infer`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .config import INTERIM, LABELS, MODELS, REPORTS, link, make_portable

COCO2OURS = {2: 0, 3: 1, 5: 2, 7: 3}           # car, motorcycle, bus, truck
NAMES = ["car", "motorcycle", "bus", "truck"]
DS = LABELS / "vehicles"
IMGSZ = 384


def _valid_images() -> pd.DataFrame:
    df = pd.read_parquet(INTERIM / "images.parquet")
    return df[df.is_valid].reset_index(drop=True)


def sample(n_per_cam: int = 10, seed: int = 0) -> pd.DataFrame:
    """~10 images per camera, spread over the day (incl. night) and wet hours."""
    df = _valid_images()
    df["hbin"] = pd.cut(df.ts.dt.hour, [5, 9, 12, 16, 18, 22], labels=False)  # peak/midday/afternoon/evening/night
    rng = np.random.default_rng(seed)
    picks = []
    for cam, g in df.groupby("camera_id"):
        per_bin = max(1, n_per_cam // g.hbin.nunique())
        for _, gb in g.groupby("hbin"):
            picks.append(gb.sample(min(per_bin, len(gb)), random_state=int(rng.integers(1e9))))
    s = pd.concat(picks).reset_index(drop=True)
    cams = sorted(s.camera_id.unique())
    rng.shuffle(cams)
    val_cams = set(cams[: len(cams) // 5])                 # 20% of cameras held out
    s["split"] = np.where(s.camera_id.isin(val_cams), "val", "train")
    return s


def prelabel(teacher: str = "yolo11x.pt") -> None:
    from ultralytics import YOLO
    s = sample()
    if DS.exists():
        shutil.rmtree(DS)
    for sp in ("train", "val"):
        (DS / "images" / sp).mkdir(parents=True); (DS / "labels" / sp).mkdir(parents=True)
    model = YOLO(str(MODELS / teacher) if (MODELS / teacher).exists() else teacher)
    for i, r in enumerate(s.itertuples()):
        stem = f"{r.camera_id}_{r.ts:%Y%m%d_%H%M%S}"
        shutil.copy(r.path, DS / "images" / r.split / f"{stem}.jpg")
        res = model.predict(r.path, imgsz=640, conf=0.30, classes=list(COCO2OURS), verbose=False)[0]
        lines = []
        for c, xywhn in zip(res.boxes.cls.int().tolist(), res.boxes.xywhn.tolist()):
            lines.append(f"{COCO2OURS[c]} " + " ".join(f"{v:.5f}" for v in xywhn))
        (DS / "labels" / r.split / f"{stem}.txt").write_text("\n".join(lines))
        if i % 200 == 0:
            print(f"[detect] prelabelled {i}/{len(s)}")
    (DS / "data.yaml").write_text(
        f"path: {DS}\ntrain: images/train\nval: images/val\nnames:\n" +
        "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    s.to_csv(DS / "sample.csv", index=False)
    print(f"[detect] {len(s)} images pre-labelled -> {DS}")


def train(epochs: int = 60) -> None:
    from ultralytics import YOLO
    make_portable()
    model = YOLO(str(MODELS / "yolo11n.pt"))
    model.train(data=str(DS / "data.yaml"), epochs=epochs, imgsz=IMGSZ, batch=32, device="mps",
                project=str(MODELS / "runs"), name="vehicles_yolo11n", exist_ok=True,
                patience=15, cos_lr=True, hsv_v=0.5, degrees=0, mosaic=1.0, close_mosaic=10,
                fliplr=0.0,  # keep left/right: traffic direction depends on image side
                plots=True, verbose=False, workers=6)
    best = MODELS / "runs" / "vehicles_yolo11n" / "weights" / "best.pt"
    shutil.copy(best, MODELS / "vehicles_yolo11n.pt")
    evaluate()


def evaluate() -> dict:
    """Student vs off-the-shelf baseline on held-out cameras (labels = teacher / corrected labels)."""
    from ultralytics import YOLO
    out = {}
    for tag, w, kw in (("student_finetuned", str(MODELS / "vehicles_yolo11n.pt"), {}),
                       ("baseline_yolo11n_coco", str(MODELS / "yolo11n.pt"), {})):
        m = YOLO(w)
        if tag.startswith("baseline"):
            # map COCO head to our 4 classes by evaluating per-image counts only
            out[tag] = _count_eval(m, coco=True)
        else:
            v = m.val(data=str(DS / "data.yaml"), imgsz=IMGSZ, split="val", device="mps", verbose=False, plots=False)
            out[tag] = dict(mAP50=float(v.box.map50), mAP50_95=float(v.box.map),
                            per_class_mAP50={NAMES[i]: float(x) for i, x in enumerate(v.box.ap50)},
                            **_count_eval(m, coco=False))
    (REPORTS / "vehicle_detector_metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def _count_eval(model, coco: bool) -> dict:
    """Mean absolute error of vehicle COUNT per image on the val split (what the analysis uses)."""
    imgs = sorted((DS / "images" / "val").glob("*.jpg"))
    err, err_night = [], []
    for p in imgs:
        gt = [l for l in (DS / "labels" / "val" / f"{p.stem}.txt").read_text().splitlines() if l.strip()]
        kw = dict(classes=list(COCO2OURS)) if coco else {}
        r = model.predict(str(p), imgsz=IMGSZ, conf=0.25, verbose=False, **kw)[0]
        e = abs(len(r.boxes) - len(gt))
        err.append(e)
        if int(p.stem.split("_")[2][:2]) >= 19:
            err_night.append(e)
    return dict(count_MAE=float(np.mean(err)), count_MAE_night=float(np.mean(err_night)) if err_night else None,
                n_val_images=len(imgs))


def infer(batch: int = 64) -> None:
    from ultralytics import YOLO
    model = YOLO(str(MODELS / "vehicles_yolo11n.pt"))
    df = _valid_images()
    rows = []
    paths = df.path.tolist()
    for i in range(0, len(paths), batch):
        res = model.predict(paths[i:i + batch], imgsz=IMGSZ, conf=0.25, device="mps", verbose=False)
        for j, r in enumerate(res):
            k = i + j
            b = r.boxes
            for c, cf, xyxy in zip(b.cls.int().tolist(), b.conf.tolist(), b.xyxy.tolist()):
                rows.append((k, c, cf, *xyxy))
        if i % (batch * 100) == 0:
            print(f"[detect] inferred {i}/{len(paths)}")
    det = pd.DataFrame(rows, columns=["img_idx", "cls", "conf", "x1", "y1", "x2", "y2"])
    det = det.merge(df[["camera_id", "ts", "slot", "path"]].reset_index(names="img_idx"), on="img_idx")
    det["cls_name"] = det.cls.map(dict(enumerate(NAMES)))
    det.to_parquet(INTERIM / "detections.parquet", index=False)
    print(f"[detect] {len(det)} detections on {len(df)} images")


# ============================================================================ v2 (after label audit)
# Audit (reports/label_audit.json) showed: teacher "truck" = 79% Thai pickups/vans (-> car); motorcycles only 20%
# recalled because COCO sees the RIDER as "person". v2 pseudo-labels fix both:
#   * teacher at 960 px, conf 0.20 (best count MAE in audit sweep)
#   * person/bicycle (conf>=0.25) not already covered by a motorcycle/car box -> motorcycle box (person box
#     extended downward to cover the bike)
#   * every teacher "truck" box re-classified by a car/truck/bus crop classifier trained on our own crop labels
DS2 = LABELS / "vehicles_v2"


def _ioa(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return max(0, x2 - x1) * max(0, y2 - y1) / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def teacher_v2_boxes(model, path: str, vconf=0.20, pconf=0.25):
    """returns list of (cls, x1, y1, x2, y2, src) in pixels; src in {teacher, rider}"""
    r = model.predict(path, imgsz=960, conf=0.15, classes=[0, 1, 2, 3, 5, 7], verbose=False)[0]
    H, W = r.orig_shape
    cls, cf, xy = r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()
    veh = [(COCO2OURS[c], b, "teacher") for c, f, b in zip(cls, cf, xy) if c in COCO2OURS and f >= vconf]
    motos = [b for c, b, _ in veh if c == 1]; others = [b for c, b, _ in veh if c != 1]
    for c, f, b in zip(cls, cf, xy):
        if c in (0, 1) and f >= pconf:
            if any(_ioa(b, m) > 0.3 for m in motos) or any(_ioa(b, o) > 0.5 for o in others):
                continue
            h = b[3] - b[1]
            nb = [b[0], b[1], b[2], min(H, b[3] + 0.6 * h)]
            veh.append((1, nb, "rider")); motos.append(nb)
    return [(c, *b, s) for c, b, s in veh], (W, H)


def prelabel_v2(crop_clf=None) -> None:
    from ultralytics import YOLO
    s = pd.read_csv(DS / "sample.csv")
    model = YOLO(str(MODELS / "yolo11x.pt"))
    if DS2.exists():
        shutil.rmtree(DS2)
    for sp in ("train", "val"):
        (DS2 / "images" / sp).mkdir(parents=True); (DS2 / "labels" / sp).mkdir(parents=True)
    rows = []
    for i, r in enumerate(s.itertuples()):
        stem = f"{r.camera_id}_{pd.Timestamp(r.ts):%Y%m%d_%H%M%S}"
        link(DS2 / "images" / r.split / f"{stem}.jpg", DS / "images" / r.split / f"{stem}.jpg")
        boxes, (W, H) = teacher_v2_boxes(model, r.path)
        for j, (c, x1, y1, x2, y2, src) in enumerate(boxes):
            rows.append(dict(split=r.split, stem=stem, path=r.path, j=j, cls=c, x1=x1, y1=y1, x2=x2, y2=y2, src=src, W=W, H=H))
        if i % 200 == 0:
            print(f"[detect v2] prelabelled {i}/{len(s)}")
    pd.DataFrame(rows).to_parquet(DS2 / "boxes_raw.parquet", index=False)
    write_v2_labels()


def write_v2_labels() -> None:
    b = pd.read_parquet(DS2 / "boxes_raw.parquet")
    fix_f = DS2 / "truck_reclass.parquet"
    if fix_f.exists():
        fx = pd.read_parquet(fix_f)[["stem", "j", "new_cls"]]
        b = b.merge(fx, on=["stem", "j"], how="left")
        b["cls"] = b.new_cls.fillna(b.cls).astype(int)
    for (sp, stem), g in b.groupby(["split", "stem"]):
        lines = [f"{r.cls} {((r.x1 + r.x2) / 2 / r.W):.5f} {((r.y1 + r.y2) / 2 / r.H):.5f} "
                 f"{((r.x2 - r.x1) / r.W):.5f} {((r.y2 - r.y1) / r.H):.5f}" for r in g.itertuples()]
        (DS2 / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines))
    for sp in ("train", "val"):                       # images with zero boxes still need an (empty) label file
        for p in (DS2 / "images" / sp).glob("*.jpg"):
            f = DS2 / "labels" / sp / f"{p.stem}.txt"
            if not f.exists():
                f.write_text("")
    (DS2 / "data.yaml").write_text(
        f"path: {DS2}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    print("[detect v2] class counts:", b.groupby(["split", "cls"]).size().to_dict())


def _v2_dataset() -> Path:
    """human-corrected labels win over v2 pseudo labels when present"""
    make_portable()
    h = LABELS / "vehicles_human" / "data.yaml"
    return h if h.exists() else DS2 / "data.yaml"


def train_v2(epochs: int = 80) -> None:
    from ultralytics import YOLO
    data = _v2_dataset()
    print(f"[detect v2] training on {data}")
    model = YOLO(str(MODELS / "yolo11n.pt"))
    model.train(data=str(data), epochs=epochs, imgsz=480, batch=32, device="mps",
                project=str(MODELS / "runs"), name="vehicles_yolo11n_v2", exist_ok=True,
                patience=20, cos_lr=True, hsv_v=0.5, degrees=0, mosaic=1.0, close_mosaic=10,
                fliplr=0.5, scale=0.6, plots=True, verbose=False, workers=6)
    shutil.copy(MODELS / "runs" / "vehicles_yolo11n_v2" / "weights" / "best.pt", MODELS / "vehicles_yolo11n_v2.pt")


def evaluate_v2() -> dict:
    """Score every model against the AUDITED val counts (labels/audit) - the honest metric."""
    from . import audit
    extra = {"student_v2_yolo11n": (str(MODELS / "vehicles_yolo11n_v2.pt"), False, 480)}
    res = audit.run(extra_models=extra)
    # mAP of student v2 on the audited val boxes (class-corrected, FP removed; missed vehicles have no box -> recall understated)
    from ultralytics import YOLO
    aud = LABELS / "vehicles_audited"
    (aud / "data.yaml").write_text(f"path: {aud}\ntrain: images/val\nval: images/val\nnames:\n" +
                                   "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    out = {}
    for tag, w in (("student_v1", MODELS / "vehicles_yolo11n.pt"), ("student_v2", MODELS / "vehicles_yolo11n_v2.pt")):
        if w.exists():
            v = YOLO(str(w)).val(data=str(aud / "data.yaml"), imgsz=480 if "v2" in tag else IMGSZ, split="val",
                                 device="mps", verbose=False, plots=False)
            out[tag] = dict(mAP50=round(float(v.box.map50), 3), mAP50_95=round(float(v.box.map), 3),
                            per_class_mAP50={NAMES[int(c)]: round(float(x), 3) for c, x in zip(v.box.ap_class_index, v.box.ap50)})
    res["mAP_vs_audited_boxes"] = out
    (REPORTS / "vehicle_detector_metrics_v2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(out, indent=1))
    return res


def infer_v2(batch: int = 64) -> None:
    """Re-run inference with the v2 student; keeps v1 output as detections_v1.parquet."""
    src = MODELS / "vehicles_yolo11n_v2.pt"
    old = INTERIM / "detections.parquet"
    if old.exists() and not (INTERIM / "detections_v1.parquet").exists():
        shutil.copy(old, INTERIM / "detections_v1.parquet")
    global IMGSZ
    prev = IMGSZ; IMGSZ = 480
    shutil.copy(src, MODELS / "vehicles_current.pt")
    try:
        _infer_with(str(src), batch)
    finally:
        IMGSZ = prev


def _infer_with(weights: str, batch: int) -> None:
    from ultralytics import YOLO
    model = YOLO(weights)
    df = _valid_images()
    rows, paths = [], df.path.tolist()
    for i in range(0, len(paths), batch):
        for j, r in enumerate(model.predict(paths[i:i + batch], imgsz=IMGSZ, conf=0.25, device="mps", verbose=False)):
            b = r.boxes
            for c, cf, xyxy in zip(b.cls.int().tolist(), b.conf.tolist(), b.xyxy.tolist()):
                rows.append((i + j, c, cf, *xyxy))
        if i % (batch * 100) == 0:
            print(f"[detect v2] inferred {i}/{len(paths)}")
    det = pd.DataFrame(rows, columns=["img_idx", "cls", "conf", "x1", "y1", "x2", "y2"])
    det = det.merge(df[["camera_id", "ts", "slot", "path"]].reset_index(names="img_idx"), on="img_idx")
    det["cls_name"] = det.cls.map(dict(enumerate(NAMES)))
    det.to_parquet(INTERIM / "detections.parquet", index=False)
    print(f"[detect v2] {len(det)} detections on {len(df)} images")


if __name__ == "__main__":
    steps = {"prelabel": prelabel, "train": train, "evaluate": evaluate, "infer": infer,
             "prelabel_v2": prelabel_v2, "write_v2_labels": write_v2_labels,
             "train_v2": train_v2, "evaluate_v2": evaluate_v2, "infer_v2": infer_v2}
    for s in (sys.argv[1:] or ["prelabel", "train", "infer"]):
        steps[s]()

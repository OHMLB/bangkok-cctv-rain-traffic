"""Bridge between our YOLO label folders and Label Studio (for human correction).

  python -m src.cctv.labeltool export --split val [--src labels/vehicles_v2]
      -> labels/export/<split>_tasks.json  (pre-annotations = current boxes) + label_config.xml
  python -m src.cctv.labeltool import --split val --file labels/export/val_done.json
      -> labels/vehicles_human/{images,labels}/<split>/ + data.yaml  (YOLO format)
Images are referenced through Label Studio local-file serving (document root = project root).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import LABELS, ROOT, link

NAMES = ["car", "motorcycle", "bus", "truck"]
COLORS = ["#22c55e", "#eab308", "#3b82f6", "#ef4444"]
EXP = LABELS / "export"
HUMAN = LABELS / "vehicles_human"

CONFIG = """<View>
  <Header value="$hint"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="label" toName="image">
{labels}
  </RectangleLabels>
</View>"""


def _hints() -> dict:
    """per-image hint from Claude's visual audit (val only): what the pre-labels are missing"""
    f, idx = LABELS / "audit" / "val_audit.txt", LABELS / "audit" / "val_index.csv"
    if not f.exists():
        return {}
    import pandas as pd
    stems = pd.read_csv(idx).set_index("gi").stem.to_dict()
    word = {"c": "car", "m": "motorcycle", "B": "bus", "T": "truck"}
    out = {}
    for line in f.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        gi, _, _, miss = [x.strip() for x in line.split("|")]
        if miss == "D":
            h = "Dense / far scene: label what you can; skip if no time"
        elif miss == "-":
            h = "Audit: no obvious missing vehicles"
        elif miss == "X":
            h = "Corrupt frame: delete all boxes"
        else:
            h = "Audit of v1 labels found MISSING (v2 boxes may already cover some): " + ", ".join(f"{t[1:]} {word[t[0]]}" for t in miss.split())
        out[stems.get(int(gi))] = h
    return out


def export(split: str, src: Path) -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    hints = _hints() if split == "val" else {}
    (EXP / "label_config.xml").write_text(CONFIG.format(labels="\n".join(
        f'    <Label value="{n}" background="{c}"/>' for n, c in zip(NAMES, COLORS))))
    tasks = []
    for img in sorted((src / "images" / split).glob("*.jpg")):
        real = img.resolve()
        rel = real.relative_to(ROOT)
        res = []
        lab = src / "labels" / split / f"{img.stem}.txt"
        for k, line in enumerate(lab.read_text().splitlines() if lab.exists() else []):
            if not line.strip():
                continue
            c, x, y, w, h = line.split(); c = int(c); x, y, w, h = map(float, (x, y, w, h))
            res.append({"id": f"{img.stem}_{k}", "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                        "original_width": 352, "original_height": 288,
                        "value": {"x": 100 * (x - w / 2), "y": 100 * (y - h / 2), "width": 100 * w, "height": 100 * h,
                                  "rotation": 0, "rectanglelabels": [NAMES[c]]}})
        tasks.append({"data": {"image": f"/data/local-files/?d={rel}", "stem": img.stem,
                               "hint": hints.get(img.stem, "Check every vehicle: fix class, delete wrong boxes, add missing ones")},
                      "predictions": [{"model_version": "teacher_v2", "result": res}]})
    out = EXP / f"{split}_tasks.json"
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1))
    print(f"[labeltool] {len(tasks)} tasks -> {out}")


def _iter_annotations(js):
    for t in js:
        stem = t.get("data", {}).get("stem") or Path(t.get("image", "")).stem
        if "annotations" in t:                                    # full JSON export
            anns = [a for a in t["annotations"] if not a.get("was_cancelled")]
            res = anns[-1]["result"] if anns else []
            yield stem, [(r["value"]["rectanglelabels"][0], r["value"]) for r in res if r.get("type") == "rectanglelabels"]
        else:                                                     # JSON-MIN export
            yield stem, [(r["rectanglelabels"][0], r) for r in t.get("label", [])]


def import_(split: str, file: Path, src: Path) -> None:
    js = json.loads(Path(file).read_text())
    for sp in ("train", "val"):
        (HUMAN / "images" / sp).mkdir(parents=True, exist_ok=True)
        (HUMAN / "labels" / sp).mkdir(parents=True, exist_ok=True)
    n = 0
    for stem, boxes in _iter_annotations(js):
        lines = []
        for name, v in boxes:
            x, y, w, h = v["x"] / 100, v["y"] / 100, v["width"] / 100, v["height"] / 100
            lines.append(f"{NAMES.index(name)} {x + w / 2:.5f} {y + h / 2:.5f} {w:.5f} {h:.5f}")
        (HUMAN / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
        dst = HUMAN / "images" / split / f"{stem}.jpg"
        if not dst.exists():
            link(dst, src / "images" / split / f"{stem}.jpg")
        n += 1
    # any split not human-labelled falls back to v2 pseudo labels
    other = "train" if split == "val" else "val"
    for img in (src / "images" / other).glob("*.jpg"):
        d = HUMAN / "images" / other / img.name
        if not d.exists():
            link(d, img)
            lf = src / "labels" / other / f"{img.stem}.txt"
            (HUMAN / "labels" / other / f"{img.stem}.txt").write_text(lf.read_text() if lf.exists() else "")
    (HUMAN / "data.yaml").write_text(f"path: {HUMAN}\ntrain: images/train\nval: images/val\nnames:\n" +
                                     "".join(f"  {i}: {nm}\n" for i, nm in enumerate(NAMES)))
    print(f"[labeltool] imported {n} human-labelled {split} images -> {HUMAN}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "import"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--src", default=str(LABELS / "vehicles_v2"))
    ap.add_argument("--file")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.split, Path(a.src))
    else:
        import_(a.split, Path(a.file), Path(a.src))

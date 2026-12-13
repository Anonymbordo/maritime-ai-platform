"""SeaDronesSee (COCO) -> YOLO formatı dönüştürücü.

Beklenen klasör yapısı:
    <coco-root>/images/{train,val}/*.jpg
    <coco-root>/annotations/instances_{train,val}.json

Kategoriler json içinden okunur; 'ignored' sınıfı atlanır.
"""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

SKIP_NAMES = {"ignored"}


def convert_split(coco_root: Path, out: Path, split: str, link: bool) -> dict:
    ann_path = coco_root / "annotations" / f"instances_{split}.json"
    data = json.loads(ann_path.read_text())

    cats = sorted(
        (c for c in data["categories"] if c["name"] not in SKIP_NAMES),
        key=lambda c: c["id"],
    )
    cat_map = {c["id"]: i for i, c in enumerate(cats)}
    names = [c["name"] for c in cats]

    images = {im["id"]: im for im in data["images"]}
    per_image = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] not in cat_map or a.get("iscrowd", 0):
            continue
        per_image[a["image_id"]].append(a)

    img_out = out / "images" / split
    lbl_out = out / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n_boxes = 0
    for img_id, im in images.items():
        w, h = im["width"], im["height"]
        src = coco_root / "images" / split / im["file_name"]
        dst = img_out / Path(im["file_name"]).name
        if not dst.exists() and src.exists():
            if link:
                dst.symlink_to(src.resolve())
            else:
                shutil.copy2(src, dst)
        lines = []
        for a in per_image.get(img_id, []):
            x, y, bw, bh = a["bbox"]
            if bw <= 1 or bh <= 1:
                continue
            cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
            lines.append(f"{cat_map[a['category_id']]} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
        (lbl_out / f"{Path(im['file_name']).stem}.txt").write_text("\n".join(lines))
        n_boxes += len(lines)

    print(f"[{split}] {len(images)} görüntü, {n_boxes} kutu")
    return {"names": names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--copy", action="store_true", help="symlink yerine kopyala")
    args = ap.parse_args()

    meta = None
    for s in args.splits:
        meta = convert_split(args.coco_root, args.out, s, link=not args.copy)

    cfg = {
        "path": str(args.out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(meta["names"])),
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    print("data.yaml yazıldı:", args.out / "data.yaml")


if __name__ == "__main__":
    main()

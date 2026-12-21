"""Convert NEU-DET Pascal VOC XML annotations to stratified YOLO train/val/test splits."""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

from src.utils.smart_logger import append_table_section

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def voc_box_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    """Convert absolute Pascal VOC pixel box into clipped normalized YOLO format."""
    xmin = max(0.0, min(xmin, float(img_w)))
    xmax = max(0.0, min(xmax, float(img_w)))
    ymin = max(0.0, min(ymin, float(img_h)))
    ymax = max(0.0, min(ymax, float(img_h)))

    box_w = max(0.0, xmax - xmin)
    box_h = max(0.0, ymax - ymin)
    x_center = (xmin + box_w / 2.0) / img_w
    y_center = (ymin + box_h / 2.0) / img_h
    norm_w = box_w / img_w
    norm_h = box_h / img_h

    return (
        max(0.0, min(1.0, x_center)),
        max(0.0, min(1.0, y_center)),
        max(0.0, min(1.0, norm_w)),
        max(0.0, min(1.0, norm_h)),
    )


def parse_voc_xml(xml_path: Path, img_w: int, img_h: int) -> tuple[list[str], str]:
    """Parse VOC XML into YOLO label lines and return primary class name for stratification."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    yolo_lines: list[str] = []
    primary_class = ""

    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().lower()
        if raw_name not in CLASS_TO_ID:
            continue
        if not primary_class:
            primary_class = raw_name

        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        xmin = float(bbox.findtext("xmin", "0"))
        ymin = float(bbox.findtext("ymin", "0"))
        xmax = float(bbox.findtext("xmax", "0"))
        ymax = float(bbox.findtext("ymax", "0"))

        xc, yc, bw, bh = voc_box_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
        if bw > 0.0 and bh > 0.0:
            yolo_lines.append(f"{CLASS_TO_ID[raw_name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return yolo_lines, primary_class


def discover_pairs(raw_dir: Path) -> list[tuple[Path, Path]]:
    """Recursively pair image files and XML annotations by filename stem."""
    images_by_stem: dict[str, Path] = {}
    for path in raw_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            images_by_stem[path.stem] = path

    pairs: list[tuple[Path, Path]] = []
    for xml_path in sorted(raw_dir.rglob("*.xml")):
        img_path = images_by_stem.get(xml_path.stem)
        if img_path is not None:
            pairs.append((img_path, xml_path))

    if not pairs:
        raise FileNotFoundError(
            f"No matched image/XML pairs found under {raw_dir}. "
            "Check that NEU-DET was extracted properly."
        )
    return pairs


def stratified_split(
    records: list[dict], train_ratio: float = 0.70, val_ratio: float = 0.15, seed: int = 42
) -> dict[str, list[dict]]:
    """Deterministically split records per class into train/val/test buckets."""
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_class[rec["primary_class"]].append(rec)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for cls_name in sorted(by_class):
        items = by_class[cls_name]
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    return splits


def draw_debug_samples(
    processed_dir: Path, debug_dir: Path, num_samples: int = 10, seed: int = 42
) -> None:
    """Render converted YOLO boxes onto random training images for visual QA."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    train_imgs = sorted((processed_dir / "images" / "train").glob("*"))
    rng = random.Random(seed)
    chosen = rng.sample(train_imgs, min(num_samples, len(train_imgs)))

    for img_path in chosen:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        label_path = processed_dir / "labels" / "train" / f"{img_path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text().splitlines():
                cls_id, xc, yc, bw, bh = map(float, line.split())
                x1 = int((xc - bw / 2.0) * w)
                y1 = int((yc - bh / 2.0) * h)
                x2 = int((xc + bw / 2.0) * w)
                y2 = int((yc + bh / 2.0) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(
                    img,
                    CLASS_NAMES[int(cls_id)],
                    (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 220, 0),
                    1,
                    cv2.LINE_AA,
                )
        cv2.imwrite(str(debug_dir / img_path.name), img)


def write_dataset_yaml(processed_dir: Path, yaml_path: Path) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "path": str(processed_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def prepare_dataset(
    raw_dir: Path, processed_dir: Path, yaml_path: Path, debug_dir: Path, seed: int = 42
) -> None:
    pairs = discover_pairs(raw_dir)
    records: list[dict] = []

    for img_path, xml_path in pairs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        yolo_lines, primary_class = parse_voc_xml(xml_path, w, h)
        if not yolo_lines or not primary_class:
            continue
        records.append(
            {
                "img_path": img_path,
                "yolo_lines": yolo_lines,
                "primary_class": primary_class,
            }
        )

    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    splits = stratified_split(records, seed=seed)
    for split_name, items in splits.items():
        img_out = processed_dir / "images" / split_name
        lbl_out = processed_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for rec in items:
            src_img: Path = rec["img_path"]
            shutil.copy2(src_img, img_out / src_img.name)
            (lbl_out / f"{src_img.stem}.txt").write_text("\n".join(rec["yolo_lines"]) + "\n")

    write_dataset_yaml(processed_dir, yaml_path)
    draw_debug_samples(processed_dir, debug_dir, num_samples=10, seed=seed)

    print(
        f"Prepared {len(records)} images -> "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
    )
    print(f"Dataset YAML written to: {yaml_path}")
    print(f"Sanity-check images saved to: {debug_dir}")

    split_rows = []
    for cls_name in CLASS_NAMES:
        tr = sum(1 for r in splits["train"] if r["primary_class"] == cls_name)
        va = sum(1 for r in splits["val"] if r["primary_class"] == cls_name)
        te = sum(1 for r in splits["test"] if r["primary_class"] == cls_name)
        split_rows.append(
            {"Class": cls_name, "Train": tr, "Val": va, "Test": te, "Total": tr + va + te}
        )
    split_rows.append(
        {
            "Class": "ALL",
            "Train": len(splits["train"]),
            "Val": len(splits["val"]),
            "Test": len(splits["test"]),
            "Total": len(records),
        }
    )
    append_table_section(
        "Phase 1: Dataset Preparation (NEU-DET Stratified Split)",
        split_rows,
        subtitle=f"Seed={seed} | Output={processed_dir}",
        csv_name="dataset_splits.csv",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/neu_det"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/neu_det"))
    parser.add_argument("--yaml-path", type=Path, default=Path("configs/neu_det.yaml"))
    parser.add_argument("--debug-dir", type=Path, default=Path("data/debug_samples"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dataset(args.raw_dir, args.out_dir, args.yaml_path, args.debug_dir, args.seed)

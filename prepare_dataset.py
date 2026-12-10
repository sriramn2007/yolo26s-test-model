#!/usr/bin/env python3
"""Prepare the YOLO dataset from a CVAT COCO 1.0 export."""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import yaml
from ultralytics.data.converter import convert_coco


SEED = 42
TRAIN_RATIO = 0.8


def find_coco_json(workspace_root: Path) -> Path:
    """Locate instances_default.json in annotations/ or workspace root."""
    candidates = [
        workspace_root / "annotations" / "instances_default.json",
        workspace_root / "instances_default.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find instances_default.json in {[str(p) for p in candidates]}"
    )


def resolve_image_path(workspace_root: Path, file_name: str) -> Path:
    """Resolve a COCO file_name (handling train/, val/, or default/ prefixes) to an existing PNG."""
    rel = Path(file_name)
    parts = rel.parts
    stripped = Path(*parts[1:]) if parts and parts[0] in {"train", "val", "default"} else rel

    candidates = [
        workspace_root / rel,
        workspace_root / "train" / stripped,
        workspace_root / "val" / stripped,
        workspace_root / "train" / rel.name,
        workspace_root / "val" / rel.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Image file not found for COCO file_name='{file_name}'")


def find_converted_label(converted_labels_root: Path, file_name: str) -> Path | None:
    """Locate the converted YOLO .txt label produced by convert_coco."""
    rel_txt = Path(file_name).with_suffix(".txt")
    parts = rel_txt.parts
    stripped_txt = (
        Path(*parts[1:]) if parts and parts[0] in {"train", "val", "default"} else rel_txt
    )

    candidates = [
        converted_labels_root / "default" / rel_txt,
        converted_labels_root / "default" / stripped_txt,
        converted_labels_root / rel_txt,
        converted_labels_root / stripped_txt,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = list(converted_labels_root.rglob(rel_txt.name))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous converted label matches for {rel_txt.name}: {matches}"
        )
    return None


def main() -> None:
    workspace_root = Path(__file__).resolve().parent
    coco_json = find_coco_json(workspace_root)

    with coco_json.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
    prefixes = Counter(str(Path(img["file_name"]).parent) for img in images)

    print("=== COCO Export Inspection ===")
    print(f"COCO JSON        : {coco_json}")
    print(f"Top-level keys   : {list(coco.keys())}")
    print(f"Images count     : {len(images)}")
    print(f"Annotations count: {len(annotations)}")
    print(f"Categories       : {categories}")
    print(f"file_name prefix : {dict(prefixes)}")

    # Verify 1-based contiguous category IDs so cls91to80=False produces 0..N-1
    expected_ids = list(range(1, len(categories) + 1))
    actual_ids = [c["id"] for c in categories]
    if actual_ids != expected_ids:
        raise ValueError(
            f"Expected contiguous 1-based category IDs {expected_ids}, got {actual_ids}"
        )
    class_names = {c["id"] - 1: c["name"] for c in categories}

    # Prepare clean output dataset directory
    dataset_dir = workspace_root / "sauvc_dataset"
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Convert COCO JSON -> YOLO labels via ultralytics convert_coco
    with tempfile.TemporaryDirectory(prefix="coco_yolo_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        ann_input_dir = tmp_path / "annotations"
        ann_input_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(coco_json, ann_input_dir / coco_json.name)

        conv_dir = tmp_path / "converted"
        convert_coco(
            labels_dir=str(ann_input_dir),
            save_dir=str(conv_dir),
            use_segments=False,
            use_keypoints=False,
            cls91to80=False,
        )
        converted_labels_root = conv_dir / "labels"

        # Resolve all images and matched label files
        records = []
        seen_names: set[str] = set()
        for img in images:
            src_img = resolve_image_path(workspace_root, img["file_name"])
            if src_img.name in seen_names:
                raise ValueError(f"Duplicate image basename detected: {src_img.name}")
            seen_names.add(src_img.name)

            label_src = find_converted_label(converted_labels_root, img["file_name"])
            label_lines: list[str] = []
            if label_src is not None:
                raw_text = label_src.read_text(encoding="utf-8").strip()
                if raw_text:
                    label_lines = raw_text.splitlines()
            records.append((src_img, label_lines))

    # Deterministic 80/20 random split
    rng = random.Random(SEED)
    shuffled = list(records)
    rng.shuffle(shuffled)
    n_train = round(len(shuffled) * TRAIN_RATIO)
    split_records = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:],
    }

    split_stats: dict[str, dict[str, int]] = {}
    class_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
    }
    sample_lines: list[tuple[str, list[str]]] = []

    for split, items in split_records.items():
        with_boxes = 0
        background = 0
        for src_img, label_lines in items:
            dst_img = dataset_dir / "images" / split / src_img.name
            dst_lbl = dataset_dir / "labels" / split / src_img.with_suffix(".txt").name
            shutil.copy2(src_img, dst_img)

            if label_lines:
                with_boxes += 1
                dst_lbl.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
                for line in label_lines:
                    cls_idx = int(line.split()[0])
                    class_counts[split][class_names[cls_idx]] += 1
                if len(sample_lines) < 5:
                    sample_lines.append((f"{split}/{dst_lbl.name}", label_lines))
            else:
                background += 1
                dst_lbl.write_text("", encoding="utf-8")

        split_stats[split] = {
            "total": len(items),
            "with_boxes": with_boxes,
            "background": background,
        }

    # Write dataset.yaml with absolute paths and exact 0-indexed class names
    dataset_yaml_path = dataset_dir / "dataset.yaml"
    dataset_yaml_data = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": class_names,
    }
    with dataset_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml_data, f, sort_keys=False)

    # Print verification report
    print("\n=== Dataset Preparation Verification Report ===")
    print(f"Dataset root : {dataset_dir.resolve()}")
    print(f"dataset.yaml : {dataset_yaml_path.resolve()}")
    print(f"Split seed   : {SEED} (ratio={TRAIN_RATIO:.0%}/{1 - TRAIN_RATIO:.0%})")
    for split in ("train", "val"):
        st = split_stats[split]
        print(
            f"  {split:<5}: {st['total']} images "
            f"({st['with_boxes']} with boxes, {st['background']} background frames)"
        )

    print("\nPer-class bounding box counts:")
    print(f"  {'ID':<3} {'Class':<15} {'Train':>8} {'Val':>8} {'Total':>8}")
    for cls_id, cls_name in class_names.items():
        tr = class_counts["train"][cls_name]
        va = class_counts["val"][cls_name]
        print(f"  {cls_id:<3} {cls_name:<15} {tr:>8} {va:>8} {tr + va:>8}")

    print("\nSample converted YOLO .txt label lines:")
    for lbl_name, lines in sample_lines[:3]:
        print(f"  [{lbl_name}]")
        for line in lines[:3]:
            print(f"    {line}")


if __name__ == "__main__":
    main()

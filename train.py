#!/usr/bin/env python3
"""Train YOLO26s on the prepared SAUVC underwater dataset."""

from __future__ import annotations

from pathlib import Path

import torch
from ultralytics import YOLO


def run_training(model_path: str, data_yaml: Path, project_dir: Path, batch: int) -> object:
    """Run YOLO26s training with underwater-safe augmentations."""
    model = YOLO(model_path)
    return model.train(
        data=str(data_yaml),
        imgsz=640,
        epochs=100,
        batch=batch,
        device=0,
        patience=20,
        hsv_h=0.01,
        hsv_s=0.5,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
        project=str(project_dir),
        name="yolo26s_640",
        exist_ok=True,
    )


def main() -> None:
    workspace_root = Path(__file__).resolve().parent
    data_yaml = workspace_root / "sauvc_dataset" / "dataset.yaml"
    project_dir = workspace_root / "runs" / "sauvc"
    weights_file = workspace_root / "yolo26s.pt"
    model_source = str(weights_file) if weights_file.is_file() else "yolo26s.pt"

    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Missing {data_yaml}. Run prepare_dataset.py before training."
        )

    batch_size = 16
    results = None
    for candidate_batch in (batch_size, 8, 4):
        try:
            print(f"Starting YOLO26s training (batch={candidate_batch}, device=0)...")
            results = run_training(model_source, data_yaml, project_dir, candidate_batch)
            batch_size = candidate_batch
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and candidate_batch > 4:
                print(
                    f"CUDA out of memory at batch={candidate_batch}; "
                    "clearing cache and retrying with smaller batch."
                )
                torch.cuda.empty_cache()
            else:
                raise

    best_pt = project_dir / "yolo26s_640" / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected trained weights not found at {best_pt}")

    print("\n=== Training Complete ===")
    print(f"Final batch size : {batch_size}")
    print(f"Best weights     : {best_pt}")
    if results is not None and hasattr(results, "results_dict"):
        metrics = results.results_dict
        print(f"Precision        : {metrics.get('metrics/precision(B)', 'N/A'):.4f}")
        print(f"Recall           : {metrics.get('metrics/recall(B)', 'N/A'):.4f}")
        print(f"mAP50            : {metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"mAP50-95         : {metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")


if __name__ == "__main__":
    main()

"""
Civic Sentinel - YOLOv11 Training Script
-------------------------------------------
Trains a YOLOv11 object detector on the pothole + garbage dataset
stored under this script's directory.

Usage:
    From the project root in PowerShell:
    .\\.venv\\Scripts\\python.exe -m pip install -r backend\\requirements.txt
    .\\.venv\\Scripts\\python.exe datasets\\images\\images\\train_yolo11.py --epochs 100 --imgsz 640 --batch 8

The best checkpoint is saved to the workspace's weights/best.pt, where
the Flask backend can load it automatically.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import yaml


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp"}


def _link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _resolve_path(path, workspace_root):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = workspace_root / path
    return path.resolve()


def _stage_dataset(data_path, labels_root, staging_root, data_config):
    staged_config = dict(data_config)
    staged_config["path"] = str(staging_root)

    for split in ("train", "val", "test"):
        image_dir = (data_path.parent / data_config[split]).resolve()
        label_dir = (labels_root / split).resolve()
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Dataset image split does not exist: {image_dir}")
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Dataset label split does not exist: {label_dir}")

        staged_image_dir = staging_root / "images" / split
        staged_label_dir = staging_root / "labels" / split
        staged_image_dir.mkdir(parents=True)
        staged_label_dir.mkdir(parents=True)

        images = [
            image for image in image_dir.iterdir()
            if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not images:
            raise FileNotFoundError(f"No images found in dataset split: {image_dir}")

        for image in images:
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"Annotation for {image.name} does not exist: {label}")
            _link_or_copy(image, staged_image_dir / image.name)
            _link_or_copy(label, staged_label_dir / label.name)

        staged_config[split] = str(staged_image_dir)

    return staged_config


def main():
    project_root = Path(__file__).resolve().parent
    workspace_root = project_root.parents[2]
    parser = argparse.ArgumentParser(description="Train YOLOv11 for Civic Sentinel")
    parser.add_argument(
        "--data",
        type=str,
        default=str(project_root / "data.yaml"),
        help="path to data.yaml (relative paths are resolved from the project root)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=str(project_root / "labels" / "labels"),
        help="labels directory (relative paths are resolved from the project root)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(workspace_root / "weights" / "yolo11s.pt"),
        help="base model file; relative paths use the project root",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", type=str, default="civic_sentinel")
    parser.add_argument("--device", type=str, default="auto", help="auto, a GPU index such as 0, or cpu")
    parser.add_argument("--workers", type=int, default=0, help="data-loader workers (0 is safest on Windows)")
    args = parser.parse_args()

    from ultralytics import YOLO
    import torch

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    data_path = _resolve_path(args.data, workspace_root)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset config file does not exist: {data_path}")

    labels_root = _resolve_path(args.labels, workspace_root)
    if not labels_root.is_dir():
        raise FileNotFoundError(f"Dataset labels directory does not exist: {labels_root}")

    model_path = _resolve_path(args.model, workspace_root)
    if not model_path.is_file():
        raise FileNotFoundError(f"Base model file does not exist: {model_path}")

    data_config = yaml.safe_load(data_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="civic_sentinel_dataset_") as temporary_directory:
        staging_root = Path(temporary_directory)
        staged_config = _stage_dataset(data_path, labels_root, staging_root, data_config)
        temporary_data_path = staging_root / "data.yaml"
        temporary_data_path.write_text(
            yaml.safe_dump(staged_config, sort_keys=False),
            encoding="utf-8",
        )

        print(f"[train] Loading base model: {model_path}")
        model = YOLO(str(model_path))

        print(f"[train] Starting training for {args.epochs} epochs @ {args.imgsz}px")
        results = model.train(
            data=temporary_data_path,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            name=args.name,
            device=device,
            workers=args.workers,
            patience=30,          # early stopping
            cos_lr=True,
            close_mosaic=10,
            degrees=10.0, scale=0.5, fliplr=0.5, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
            augment=True,         # built-in augmentations (flip, mosaic, hsv jitter)
            project=str(workspace_root / "runs" / "detect"),
        )

        # Evaluate on validation set
        print("[train] Running validation...")
        metrics = model.val()
        print(f"[train] mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
        best_path = Path(model.trainer.save_dir) / "weights" / "best.pt"

    target_path = workspace_root / "weights" / "best.pt"
    if best_path.exists():
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, target_path)
        print(f"\n[train] Done! Best weights saved at: {best_path}")
        print(f"[train] Backend REAL mode activated with: {target_path}")
    else:
        print(f"\n[train] Training finished, but best.pt was not found at: {best_path}")


if __name__ == "__main__":
    main()
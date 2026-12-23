"""Reproducible Ultralytics YOLOv8 training script for Variant A (YOLOv8n) and Variant B (YOLOv8s)."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    DEFAULT_DATASET_DIR,
    DEFAULT_IMAGE_SIZE,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    ensure_output_dirs,
    set_global_seed,
)
from src.data_loader import export_ultralytics_dataset_yaml
from src.models import get_variant_config, load_yolo_model


def plot_learning_curves(results_csv: Path, variant_key: str, output_path: Path) -> dict:
    """Plot Ultralytics training/validation losses and mAP curves from results.csv."""
    if not results_csv.exists():
        return {}

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return {}

    epochs = df["epoch"] + 1 if "epoch" in df.columns else range(1, len(df) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    # 1. Box Loss
    if "train/box_loss" in df.columns:
        axes[0].plot(epochs, df["train/box_loss"], marker="o", markersize=3, label="Train Box")
    if "val/box_loss" in df.columns:
        axes[0].plot(epochs, df["val/box_loss"], marker="s", markersize=3, label="Val Box")
    axes[0].set_title("Box Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # 2. Classification Loss
    if "train/cls_loss" in df.columns:
        axes[1].plot(epochs, df["train/cls_loss"], marker="o", markersize=3, label="Train Cls")
    if "val/cls_loss" in df.columns:
        axes[1].plot(epochs, df["val/cls_loss"], marker="s", markersize=3, label="Val Cls")
    axes[1].set_title("Classification Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    # 3. Validation mAP
    if "metrics/mAP50(B)" in df.columns:
        axes[2].plot(epochs, df["metrics/mAP50(B)"], marker="o", markersize=3, label="mAP@0.5")
    if "metrics/mAP50-95(B)" in df.columns:
        axes[2].plot(epochs, df["metrics/mAP50-95(B)"], marker="s", markersize=3, label="mAP@0.5:0.95")
    axes[2].set_title("Validation Detection Accuracy (mAP)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("mAP")
    axes[2].set_ylim(0, 1.0)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend()

    fig.suptitle(f"Training History - Variant {variant_key} (Ultralytics YOLOv8)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return {col: [float(v) for v in df[col].tolist()] for col in df.columns}


def train_variant(
    variant_key: str,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    epochs: int = 35,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_boxes_per_image: Optional[int] = 40,
    cache: str = "disk",
    workers: int = 4,
    seed: int = RANDOM_SEED,
    use_augmentation: bool = True,
    load_pretrained_backbone: bool = True,
) -> dict:
    """Train one Ultralytics YOLOv8 variant with cosine LR, mosaic/mixup, and early stopping."""
    import torch
    import ultralytics

    ensure_output_dirs()
    set_global_seed(seed)

    cfg = get_variant_config(variant_key)
    bs = batch_size if batch_size is not None else cfg.default_batch_size
    lr = learning_rate if learning_rate is not None else cfg.default_learning_rate

    yolo_data_dir = RESULTS_DIR / "yolo_data"
    data_yaml_path, split_stats = export_ultralytics_dataset_yaml(
        dataset_dir=dataset_dir,
        output_dir=yolo_data_dir,
        use_stratified=True,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        max_boxes_per_image=max_boxes_per_image,
        seed=seed,
    )
    if split_stats.get("train_images", 0) == 0 or split_stats.get("valid_images", 0) == 0:
        raise RuntimeError(f"Empty train/valid records from {dataset_dir}")

    model = load_yolo_model(cfg.key, pretrained=load_pretrained_backbone)

    run_project = MODELS_DIR / "runs"
    run_name = f"variant_{cfg.key.lower()}"

    aug_kwargs = (
        {
            "mosaic": 1.0,
            "mixup": 0.15,
            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "degrees": 10.0,
            "scale": 0.5,
            "fliplr": 0.5,
        }
        if use_augmentation
        else {
            "mosaic": 0.0,
            "mixup": 0.0,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "scale": 0.0,
            "fliplr": 0.0,
        }
    )

    t0 = time.perf_counter()
    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        imgsz=image_size,
        batch=bs,
        lr0=lr,
        cos_lr=True,
        amp=True,
        cache=cache if cache != "none" else False,
        workers=workers,
        patience=8,
        close_mosaic=5,
        seed=seed,
        project=str(run_project),
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
        **aug_kwargs,
    )
    elapsed_sec = time.perf_counter() - t0

    save_dir = Path(getattr(results, "save_dir", run_project / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    src_ckpt = best_pt if best_pt.exists() else last_pt
    if not src_ckpt.exists():
        raise FileNotFoundError(f"Expected trained Ultralytics weights in {save_dir / 'weights'}")

    ckpt_path = MODELS_DIR / cfg.checkpoint_filename
    shutil.copy2(src_ckpt, ckpt_path)

    results_csv = save_dir / "results.csv"
    csv_log_path = METRICS_DIR / f"history_variant_{cfg.key.lower()}.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, csv_log_path)

    hist_clean = plot_learning_curves(
        results_csv,
        cfg.key,
        FIGURES_DIR / f"learning_curves_variant_{cfg.key.lower()}.png",
    )

    total_params = sum(p.numel() for p in model.model.parameters())
    best_map50 = max(hist_clean.get("metrics/mAP50(B)", [0.0])) if hist_clean else 0.0
    best_map50_95 = max(hist_clean.get("metrics/mAP50-95(B)", [0.0])) if hist_clean else 0.0

    metadata = {
        "variant": cfg.key,
        "display_name": cfg.display_name,
        "preset": cfg.preset,
        "seed": seed,
        "image_size": image_size,
        "batch_size": bs,
        "learning_rate": lr,
        "epochs_requested": epochs,
        "epochs_ran": len(hist_clean.get("epoch", [])) if hist_clean else epochs,
        "train_samples": split_stats.get("train_images", 0),
        "val_samples": split_stats.get("valid_images", 0),
        "skipped_noisy_images": split_stats.get("skipped_noisy_images", 0),
        "max_boxes_per_image": max_boxes_per_image,
        "use_augmentation": use_augmentation,
        "load_pretrained_backbone": load_pretrained_backbone,
        "total_params": int(total_params),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
        "best_val_mAP50": round(float(best_map50), 4),
        "best_val_mAP50_95": round(float(best_map50_95), 4),
        "training_seconds": round(elapsed_sec, 2),
        "device": "GPU" if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "platform": platform.platform(),
        "history": hist_clean,
    }

    meta_path = METRICS_DIR / f"train_summary_variant_{cfg.key.lower()}.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved trained weights to {ckpt_path}")
    print(f"Saved training summary to {meta_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Smart Waste Ultralytics YOLOv8 Variant A or B.")
    parser.add_argument("--variant", choices=["A", "B", "a", "b"], required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--max-boxes-per-image",
        type=int,
        default=40,
        help="Skip train/valid images with more than this many overlapping boxes (0 to disable).",
    )
    parser.add_argument(
        "--cache",
        choices=["ram", "disk", "none"],
        default="disk",
        help="Image caching mode for faster epochs ('disk' is fast & RAM-safe on Colab).",
    )
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    train_variant(
        variant_key=args.variant.upper(),
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        image_size=args.image_size,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_boxes_per_image=args.max_boxes_per_image if args.max_boxes_per_image > 0 else None,
        cache=args.cache,
        workers=args.workers,
        seed=args.seed,
        use_augmentation=not args.no_aug,
        load_pretrained_backbone=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()

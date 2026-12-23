"""TensorFlow/Keras Sequential API baseline classifier and sliding-window cost analysis for CCP."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import (
    CLASS_NAMES,
    DEFAULT_DATASET_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    RANDOM_SEED,
    ensure_output_dirs,
    set_global_seed,
)
from src.data_loader import SampleRecord, load_split_records, yolo_norm_to_xyxy_pixels


def _extract_cropped_samples(
    records: List[SampleRecord],
    crop_size: int = 160,
    max_crops: Optional[int] = None,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop ground-truth bounding boxes from records into (N, crop_size, crop_size, 3) arrays."""
    candidates: List[Tuple[Path, np.ndarray, int]] = []
    for rec in records:
        boxes = yolo_norm_to_xyxy_pixels(rec.boxes_xywh_norm, rec.width, rec.height)
        for box, cls_id in zip(boxes, rec.classes):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            if (x2 - x1) >= 12 and (y2 - y1) >= 12:
                candidates.append((rec.image_path, np.array([x1, y1, x2, y2]), int(cls_id)))

    if max_crops is not None and max_crops > 0 and len(candidates) > max_crops:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(candidates), size=max_crops, replace=False)
        candidates = [candidates[int(i)] for i in sorted(indices)]

    images: List[np.ndarray] = []
    labels: List[int] = []
    last_path: Optional[Path] = None
    last_img: Optional[Image.Image] = None

    for img_path, box, cls_id in candidates:
        if img_path != last_path:
            last_img = Image.open(img_path).convert("RGB")
            last_path = img_path
        assert last_img is not None
        crop = last_img.crop((int(box[0]), int(box[1]), int(box[2]), int(box[3])))
        crop = crop.resize((crop_size, crop_size), Image.Resampling.BILINEAR)
        images.append(np.asarray(crop, dtype=np.float32))
        labels.append(cls_id)

    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def build_keras_sequential_cnn(
    crop_size: int = 160,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = 1e-3,
    seed: int = RANDOM_SEED,
):
    """Build a TensorFlow/Keras Sequential API CNN using MobileNetV2 transfer learning."""
    import tensorflow as tf

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.08, seed=seed),
            tf.keras.layers.RandomZoom(0.10, seed=seed),
        ],
        name="waste_crop_augmentation",
    )

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(crop_size, crop_size, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(crop_size, crop_size, 3)),
            augmentation,
            tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0),
            backbone,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.30, seed=seed),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.20, seed=seed),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="keras_sequential_mobilenetv2",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _plot_keras_curves(history_dict: dict, output_path: Path) -> None:
    """Plot training and validation loss and accuracy curves for the Keras Sequential CNN."""
    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, history_dict["loss"], marker="o", label="Train Loss")
    if "val_loss" in history_dict:
        axes[0].plot(epochs, history_dict["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Keras Sequential CNN — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    if "accuracy" in history_dict:
        axes[1].plot(epochs, history_dict["accuracy"], marker="o", label="Train Acc")
    if "val_accuracy" in history_dict:
        axes[1].plot(epochs, history_dict["val_accuracy"], marker="s", label="Val Acc")
    axes[1].set_title("Keras Sequential CNN — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Save a clean confusion matrix heatmap for the Keras Sequential CNN."""
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="True Class",
        xlabel="Predicted Class",
        title="Keras Sequential CNN — Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def compute_sliding_window_cost(
    image_size: int = 512,
    window_sizes: Tuple[int, ...] = (64, 128, 256),
    stride_ratio: float = 0.25,
    single_crop_latency_ms: float = 15.0,
) -> Dict[str, object]:
    """Compute theoretical sliding-window detector cost using the lecture cost formula.

    Total windows W = sum_s ((floor((H - s) / stride) + 1) * (floor((W - s) / stride) + 1)).
    """
    per_scale = []
    total_windows = 0
    for win in window_sizes:
        stride = max(1, int(round(win * stride_ratio)))
        steps = max(1, (image_size - win) // stride + 1)
        windows = steps * steps
        total_windows += windows
        per_scale.append({"window_size": win, "stride": stride, "windows": windows})

    est_latency_ms = total_windows * single_crop_latency_ms
    payload = {
        "candidate": "Sliding-Window CNN Detector (Theoretical Lecture Cost Formula)",
        "image_size": image_size,
        "stride_ratio": stride_ratio,
        "per_scale": per_scale,
        "total_windows_per_image": total_windows,
        "single_crop_latency_ms": round(float(single_crop_latency_ms), 3),
        "estimated_total_latency_ms": round(float(est_latency_ms), 2),
        "estimated_fps": round(1000.0 / max(est_latency_ms, 1e-6), 4),
    }
    out_path = METRICS_DIR / "sliding_window_cost.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_keras_baseline(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    epochs: int = 15,
    crop_size: int = 160,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    max_train_crops: Optional[int] = 6000,
    max_val_crops: Optional[int] = 1500,
    max_test_crops: Optional[int] = 1000,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """Train and evaluate the TensorFlow/Keras Sequential CNN on the same stratified split."""
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

    ensure_output_dirs()
    set_global_seed(seed)

    train_records = load_split_records(dataset_dir, "train", seed=seed, use_stratified=True)
    val_records = load_split_records(dataset_dir, "valid", seed=seed, use_stratified=True)
    test_records = load_split_records(dataset_dir, "test", seed=seed, use_stratified=True)

    x_train, y_train = _extract_cropped_samples(train_records, crop_size=crop_size, max_crops=max_train_crops, seed=seed)
    x_val, y_val = _extract_cropped_samples(val_records, crop_size=crop_size, max_crops=max_val_crops, seed=seed)
    x_test, y_test = _extract_cropped_samples(test_records, crop_size=crop_size, max_crops=max_test_crops, seed=seed)

    if len(x_train) == 0 or len(x_val) == 0 or len(x_test) == 0:
        raise RuntimeError(f"Empty cropped samples from {dataset_dir}")

    model = build_keras_sequential_cnn(crop_size=crop_size, learning_rate=learning_rate, seed=seed)

    ckpt_path = MODELS_DIR / "keras_sequential_cnn.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    train_seconds = time.perf_counter() - t0

    hist_clean = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    _plot_keras_curves(hist_clean, FIGURES_DIR / "learning_curves_keras_cnn.png")
    return hist_clean

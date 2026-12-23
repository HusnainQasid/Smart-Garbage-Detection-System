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



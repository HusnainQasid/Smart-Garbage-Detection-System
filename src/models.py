"""Model factory for comparing two Ultralytics YOLOv8 detector variants."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.config import MODEL_VARIANTS, ModelVariantConfig


def get_variant_config(variant_key: str) -> ModelVariantConfig:
    """Resolve 'A' or 'B' into a ModelVariantConfig."""
    key = variant_key.strip().upper()
    if key not in MODEL_VARIANTS:
        raise ValueError(f"Unknown variant '{variant_key}'. Expected one of {list(MODEL_VARIANTS)}.")
    return MODEL_VARIANTS[key]


def load_yolo_model(
    variant_key: str,
    weights_path: Optional[Path] = None,
    pretrained: bool = True,
):
    """Instantiate an Ultralytics YOLOv8 detector for Variant A (YOLOv8n) or Variant B (YOLOv8s)."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required for the upgraded YOLOv8 pipeline. "
            "Install it with: pip install ultralytics"
        ) from exc

    cfg = get_variant_config(variant_key)
    if weights_path is not None and weights_path.exists():
        return YOLO(str(weights_path))

    source = cfg.preset if pretrained else cfg.preset.replace(".pt", ".yaml")
    return YOLO(source)

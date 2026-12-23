# Detector weights

The supplied Ultralytics YOLOv8s checkpoint is `models/variant_b_yolov8s.pt` (22,502,634 bytes). Select B for the demo. Variant A results are included, but its trained YOLOv8n checkpoint is absent. The model factory can load generic pretrained weights, which cannot reproduce the waste results.

See `python -m src.train --help` for training options. The full dataset is required for retraining.

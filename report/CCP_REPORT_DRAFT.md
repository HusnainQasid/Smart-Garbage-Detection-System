# AI-Based Smart Waste Detection and Sorting System

**Course:** Deep Learning Theory (AI335) — Complex Computing Problem (CCP)  
**Institution:** NASTP Institute of Information Technology  
**Section:** BSAI Fall 2024 | **Semester:** Fall-2026  
**Resource Person:** Lec. M. Haseeb  
**Submission File Name:** `<LeaderRegID>_CCP_AI335.pdf` *(export to PDF: A4, 11 pt, ≤ 12 pages)*

## Team Members (4 Students)

| # | Student Name | Registration ID | Role | GitHub Handle |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `Husnain Ali` | `F2024TF053` | Team Leader — Dataset & Preprocessing | `<@handle1>` |
| 2 | `Bassam Bin Abid` | `F2024AI022` | Keras Sequential Baseline & Cost Analysis | `<@handle2>` |
| 3 | `Rameel Faraz` | `F2024AI023` | YOLOv8s Detection, Evaluation & Error Analysis | `<@handle3>` |
| 4 | `Muhammad Arham Kashif` | `F2024AI010` | Streamlit App, Integration & Documentation | `<@handle4>` |

### Contribution Table

| Member | Tasks Completed | Key Files / Deliverables |
| :--- | :--- | :--- |
| `Husnain Ali` (`F2024TF053`) | Dataset sourcing, integrity audit, duplicate check, stratified 70/20/10 split (`seed=42`), box-aware preprocessing & YAML export | `src/config.py`, `src/data_loader.py`, `src/preprocessing.py`, `data/splits_stratified_seed42.json`, `results/metrics/dataset_audit.json` |
| `Bassam Bin Abid` (`F2024AI022`) | TensorFlow/Keras `Sequential` API CNN (`MobileNetV2` transfer learning), learning curves, confusion matrix, sliding-window lecture cost formula | `src/keras_baseline.py`, `results/metrics/eval_test_keras_cnn.json`, `results/metrics/sliding_window_cost.json`, `results/figures/learning_curves_keras_cnn.png` |
| `Rameel Faraz` (`F2024AI023`) | Ultralytics `YOLOv8s` training on Colab T4 GPU (AMP, cosine LR, mosaic/mixup), held-out test evaluation, failure-case mining | `src/models.py`, `src/train.py`, `src/evaluate.py`, `models/variant_b_yolov8s.pt`, `results/metrics/eval_test_variant_b.json`, `results/failures/variant_b/` |
| `Muhammad Arham Kashif` (`F2024AI010`) | Inference pipeline, 6-class recycling rule table, Streamlit web app (Upload + Live Camera + Dark Glass UI), report & slides compilation | `src/predict.py`, `src/recycling_rules.py`, `app/streamlit_app.py`, `README.md`, `notebooks/LeaderRegID_CCP_AI335.ipynb` |

**Repository:** <INSERT_ACTUAL_REPOSITORY_URL>
**Dataset (Google Drive):** https://drive.google.com/file/d/1R0s11Ibcm_XE3BxnDEju8G-tWXi8atSM/view?usp=sharing  
**Colab & Trained Model (Google Drive):** https://drive.google.com/drive/folders/18fA79vSyFTH9H8QvXWh-R8G0vSZwdc_2?usp=sharing

---

## Abstract

Improper sorting of municipal and campus waste causes recyclable materials to be contaminated, reducing recovery rates and increasing landfill burden. Automating multi-object waste detection on consumer hardware requires balancing conflicting engineering requirements: accurate localization across visually ambiguous materials, real-time inference speed, compact model size, and resilience to noisy, imbalanced training data. This study formulates smart waste sorting as a six-class computer vision problem (`BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`) using the public Roboflow `garbage-classification-3` dataset (10,464 stratified images, 74,073 bounding boxes). We compare three candidate deep learning solutions backed by published literature: (1) a TensorFlow/Keras `Sequential` API CNN using `MobileNetV2` transfer learning, (2) a classical multi-scale sliding-window CNN detector analyzed via the theoretical window-cost formula, and (3) a single-shot Ultralytics `YOLOv8s` object detector. All trained candidates are evaluated on the exact same stratified split (`seed=42`). Experimental results show that the Keras `Sequential` CNN achieves `87.2%` accuracy (`0.7479` macro F1, `11.08 MB`, `84.82 ms/crop`) on pre-cropped objects but cannot localize or count multiple items in full scenes; extending it via sliding windows requires `1,035` windows per `512×512` image (`~87.8 s/image`, `0.0114 FPS`). By contrast, `YOLOv8s` performs full-scene multi-object detection in `20.79 ms/image` (`48.11 FPS`, `21.46 MB`) with `mAP@0.5 = 0.4172`, `Precision = 0.5812`, and `Recall = 0.3084` across 725 test images (`GLASS` AP@0.5 = `0.6879`, `METAL` AP@0.5 = `0.6091`). We select `YOLOv8s` for deployment inside an interactive Streamlit sorting assistant and analyze class imbalance and dense-box annotation noise as primary drivers of missed detections.

---

## 1. Introduction

Global waste generation continues to rise, and manual sorting remains labor-intensive, inconsistent, and vulnerable to contamination when recyclables, organics, and general waste are mixed in a single bin [1]. Computer-vision-based waste sorting offers a scalable alternative for smart bins, campus recycling stations, and Material Recovery Facilities (MRFs). Unlike simple image classification—which assigns a single label to an entire image—real-world waste sorting requires **multi-object detection**: simultaneously localizing multiple items with bounding boxes, classifying each material, counting items per category, and mapping them to actionable disposal guidance.

This problem qualifies as a Complex Computing Problem (CCP) because no single deep learning architecture dominates across all requirements:
- **Classification accuracy vs. spatial localization:** Lightweight CNN classifiers excel on centered single-object crops but cannot locate multiple overlapping items.
- **Detection accuracy vs. inference speed & model size:** Larger detectors improve representation of ambiguous materials (e.g., clear `GLASS` vs. `PLASTIC`) at the expense of latency and memory footprint.
- **Recall vs. precision:** Lowering the confidence threshold recovers more recyclable items (higher recall) but increases false-positive boxes on cluttered backgrounds (lower precision).
- **Small/noisy data vs. generalization:** Public waste datasets exhibit extreme class imbalance and dense bounding-box noise, creating a risk of overfitting.

This report presents a literature-grounded comparison of three deep learning candidates, implements a reproducible TensorFlow/Keras `Sequential` API baseline alongside an Ultralytics `YOLOv8s` detector on the same stratified split (`seed=42`), documents quantitative results and failure cases, and justifies the selected architecture for an interactive sorting application.

---

## 2. Related Work (Literature Review)

Early deep learning approaches to automated waste sorting relied on CNN image classifiers. Yang and Thung [2] introduced the **TrashNet** dataset and benchmarked CNNs and SVMs for six-class single-object waste classification, demonstrating the viability of visual material recognition while noting difficulties under varied lighting and backgrounds. To reduce compute requirements for edge devices, Sandler et al. [3] introduced **MobileNetV2**, utilizing inverted residuals and linear bottlenecks to drastically cut parameter counts and multiply-adds with strong ImageNet transfer-learning performance.

However, single-label classifiers assume each image contains one isolated item. Proença and Simões [1] introduced **TACO** (*Trash Annotations in Context*) to move waste recognition toward real-world object detection in cluttered environments, highlighting that localization, occlusion, small objects, and severe class imbalance make field waste detection substantially harder than curated close-up classification.

For object detection, region-based two-stage detectors such as **Faster R-CNN** [4] separate proposal generation from classification, achieving strong localization accuracy at higher computational cost. By contrast, **YOLO (You Only Look Once)** [5] formulated detection as a single-shot regression problem over spatial grids, enabling real-time multi-object localization in one forward pass. Subsequent refinements in **YOLOv8** [6] adopted anchor-free detection heads, decoupled classification/regression branches, Complete IoU (CIoU) box loss [7], and strong online augmentations such as **Mosaic** [8] to improve multi-scale generalization. This body of work directly motivates comparing a lightweight transfer-learning CNN classifier (`MobileNetV2`), a theoretical sliding-window extension of that classifier, and a modern single-shot detector (`YOLOv8s`).

---

## 3. Problem Identification and Dataset Understanding

### 3.1 Pre-Experiment Success Measures & Thresholds

Before running experiments, the team established target thresholds for a practical campus smart-bin sorting assistant:

| Measure | Pre-Experiment Threshold | Rationale |
| :--- | :---: | :--- |
| Multi-object localization capability | Required (bounding boxes + counts) | Real images frequently contain multiple waste items |
| Detection Accuracy (`mAP@0.5`) | ≥ 0.40 (initial baseline) / ≥ 0.65 (ideal) | Usable baseline under noisy public annotations |
| Classification Accuracy (cropped baseline) | ≥ 80% | Confirms material separability when localized |
| Inference Latency (full image) | ≤ 150 ms/image (≥ 6.7 FPS) | Smooth interactive web & smart-bin response |
| Checkpoint Size | ≤ 50 MB | Easy download, deployment, and local CPU loading |

### 3.2 Requirements, Constraints, and Conflicts

1. **R1 — Multi-Object Localization & Counting:** Must detect, localize (bounding boxes), and count multiple items per image.
2. **R2 — High Material Accuracy:** Accurately distinguish visually similar classes (`PLASTIC` vs. `GLASS`, `PAPER` vs. `CARDBOARD`).
3. **R3 — Real-Time Inference Speed:** Fast full-image inference (≤ 150 ms/image) for interactive use and future smart-bin integration.
4. **R4 — Compact Footprint & Reproducibility:** Model checkpoint ≤ 50 MB, trained with fixed seed (`42`) and reproducible public code.
5. **R5 — Data & Label Quality Robustness:** Handle severe class imbalance and dense overlapping annotations without collapsing to false positives.

**Conflicting Requirements:**
- **R2 (Accuracy) vs. R3 (Speed) & R4 (Size):** Higher-capacity models and multi-scale sliding windows improve classification/localization detail but increase latency and memory footprint.
- **Recall vs. Precision (within R2):** Lowering the confidence threshold detects more true waste items (higher recall) but floods scenes with false-positive boxes (lower precision).
- **R5 (Small/Noisy Data) vs. Generalization (R2):** Training larger models for longer on noisy, close-up waste labels increases overfitting risk rather than real-world accuracy.

**Stakeholder Priority:** Primary stakeholders are **everyday users** (quick, clear bin guidance), **facility/campus operators** (accurate sorting to prevent batch contamination), and **affected communities/environment** (higher recycling recovery). We prioritize **operator reliability (low false positives/correct bin routing) and user responsiveness** first, with a clear disclaimer that local municipal recycling rules take precedence.

### 3.3 Dataset Description, Audit & Preprocessing

- **Source:** Roboflow Universe — `material-identification/garbage-classification-3` (Version 2) [9]
- **Licence:** Creative Commons Attribution 4.0 (`CC BY 4.0`)
- **Data Type:** RGB images (`416×416` resolution) with YOLO-format bounding-box labels `[class_id, x_c, y_c, w, h]` normalized to `[0, 1]`.
- **Classes (6):** `BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`.

**Raw Audit Findings (`results/metrics/dataset_audit.json`):**
- Total files: `7,324` train + `2,098` valid + `1,042` test = **10,464 images** (0 corrupt, 0 missing/orphan labels, 0 exact cross-split duplicates).
- **Critical raw-split defect discovered:** The raw `test` split contained **0 `GLASS` images** and only `20` `CARDBOARD` boxes, while `valid` contained only `15` `PAPER` images.
- **Dense box noise:** Training images averaged `7.05` boxes/image with up to **`358` overlapping boxes in a single `416×416` image** (e.g., clustered food fragments labeled individually).

**Stratified Split Fix (`data/splits_stratified_seed42.json`, `seed=42`):**
To ensure every class appears in all splits without duplicating data, we rebuilt a **70% / 20% / 10% stratified split** based on each image's dominant class:

| Split | Images | Total Boxes | BIODEGRADABLE | CARDBOARD | GLASS | METAL | PAPER | PLASTIC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | 7,324 | 50,561 | 30,279 (59.9%) | 3,280 | 5,724 | 4,244 | 3,094 | 3,940 |
| **Valid (20%)** | 2,093 | 15,615 | 9,791 (62.7%) | 1,024 | 1,427 | 1,039 | 882 | 1,452 |
| **Test (10%)** | 1,047 | 7,897 | 5,325 (67.4%) | 392 | 658 | 558 | 411 | 553 |

![Stratified Class Balance Across Train, Valid, and Test Splits](../results/figures/class_balance_stratified.png)
*Figure 1: Stratified 70/20/10 class distribution across train, validation, and test splits (`seed=42`).*

![Sample Ground-Truth Bounding Boxes](../results/figures/sample_ground_truth_grid.png)
*Figure 2: Representative ground-truth bounding-box annotations across the six waste classes.*

![Box-Aware Augmentation Preview](../results/figures/augmentation_preview.png)
*Figure 3: Examples of preprocessing and augmentation applied during training.*

**Preprocessing & Augmentation:**
- **Keras `Sequential` CNN:** Ground-truth boxes cropped (min `12×12 px`), resized to `160×160`, pixel scaling to `[-1, 1]`, online `RandomFlip`, `RandomRotation(0.08)`, and `RandomZoom(0.10)`.
- **Ultralytics `YOLOv8s`:** Filtered ultra-noisy train/valid images with `> 40` overlapping boxes, resized to `512×512`, and applied **Mosaic (1.0)**, **MixUp (0.15)**, HSV jitter, random rotation (`±10°`), scale (`0.5`), and horizontal flip (`0.5`). Mosaic was disabled for the final 5 epochs (`close_mosaic=5`) to sharpen bounding-box localization.

---

## 4. Methodology & Candidate Architecture Comparison

| Candidate | Architecture & Task | Strengths (from Research) | Weaknesses (from Research) | Expected Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Candidate 1: Keras `Sequential` CNN** (`MobileNetV2`) [3] | Transfer-learning CNN classifier on pre-cropped boxes (`tf.keras.Sequential`) | Very compact (`~2.4M` params); strong ImageNet feature transfer; fast to train on small datasets [3] | Single-label output only; no bounding-box localization or multi-object counting [2], [4] | High accuracy on clean single crops; unusable standalone on multi-item scenes |
| **Candidate 2: Sliding-Window CNN Detector** [4] | Applies Candidate 1 densely across multi-scale windows (`64`, `128`, `256` px; stride `0.25`) | Reuses a simple CNN classifier to approximate localization without specialized detection heads | Extreme computational redundancy; thousands of overlapping crops per image (lecture cost formula) [4], [5] | Prohibitive latency (tens of seconds/image); impractical for real-time sorting |
| **Candidate 3: Ultralytics `YOLOv8s`** [5], [6], [7] | Anchor-free single-shot object detector with CIoU box loss & Mosaic/MixUp | Unified localization + classification in one pass; real-time speed; strong multi-scale feature pyramid [5], [6], [8] | Sensitive to severe class imbalance and noisy/dense labels; larger checkpoint than `MobileNetV2` [1], [6] | Best balance of real-time speed, full-scene multi-object detection, and deployment size |

**Lecture Cost Formula (Candidate 2 — Sliding-Window CNN):**
For a square image of size `H = W = 512`, window size `s`, and stride `d = round(0.25 × s)`:

$$W_{\text{total}} = \sum_{s \in \{64, 128, 256\}} \left(\left\lfloor \frac{H - s}{d} \right\rfloor + 1\right)^2 = 29^2 + 13^2 + 5^2 = 841 + 169 + 25 = 1{,}035\text{ windows/image}$$

Using the measured single-crop latency of Candidate 1 (`84.816 ms/crop`), total theoretical inference time is:

$$T_{\text{est}} = 1{,}035 \times 84.816\text{ ms} = 87{,}784.47\text{ ms/image} \approx 87.8\text{ s/image}\quad (0.0114\text{ FPS})$$

---

## 5. Experimental Setup

- **Reproducibility:** Global seed fixed to `42`; identical stratified manifest (`data/splits_stratified_seed42.json`) across all runs.
- **Hardware:** Google Colab **T4 GPU** for training and evaluation; local Windows Python `3.12` CPU for Streamlit inference testing.
- **Candidate 1 (`src/keras_baseline.py`):** TensorFlow `2.22.0` / Keras `Sequential` API, frozen `MobileNetV2` backbone + `GlobalAveragePooling2D` + `Dropout(0.30)` + `Dense(128, relu)` + `Dropout(0.20)` + `Dense(6, softmax)`, Adam (`lr=1e-3`), `ReduceLROnPlateau`, `EarlyStopping`, 15 epochs, batch size `32`, `6,000` train / `1,500` val / `1,000` test crops (`160×160`).
- **Candidate 3 (`src/train.py`, `src/evaluate.py`):** Ultralytics `YOLOv8s` (`yolov8s.pt` COCO transfer learning), `imgsz=512`, `batch=32`, `amp=True`, `cos_lr=True`, `cache="disk"`, `patience=8`, `close_mosaic=5`; evaluated on `725` held-out test images at `conf=0.25`, `IoU=0.50`.
- **Single Reproducible Notebook:** `notebooks/LeaderRegID_CCP_AI335.ipynb` (rename with Leader RegID for portal submission).

---

## 6. Results and Analysis

### 6.1 Overall Quantitative Comparison

| Candidate | Task Type | Total Params | Train Time (s) | Latency (ms/img) | FPS | Size (MB) | Primary Accuracy Metric | Macro / Overall F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Keras `Sequential` CNN** (`MobileNetV2`) | Crop Classifier | 2,422,726 *(164,742 trainable)* | 156.01 | 84.82 *(per crop)* | 11.79 *(crops)* | 11.08 | **87.2% Acc** *(single crop)* | 0.7479 *(macro)* |
| **Sliding-Window CNN** *(Cost Formula)* | Full-Image Detector | 2,422,726 | N/A | **87,784.47** *(est.)* | **0.0114** | 11.08 | Theoretical upper bound ≤ 87.2% | — |
| **Ultralytics `YOLOv8s`** *(Variant B)* | **Full-Image Detector** | 11,137,922 | 3,948.19 *(prior run log)* | **20.79** *(full image)* | **48.11** | **21.46** | **mAP@0.5 = 0.4172** *(mAP@0.5:0.95 = 0.3124)* | 0.4030 *(P=0.5812, R=0.3084)* |

*(Note: Verify `YOLOv8s` `training_seconds` if re-trained; `3,948.19 s` reflects the recorded prior Colab training summary in `train_summary_variant_b.json`.)*

![Keras Sequential CNN Learning Curves](../results/figures/learning_curves_keras_cnn.png)
*Figure 4: Training and validation loss/accuracy curves for Candidate 1 (TensorFlow/Keras `Sequential` CNN with `MobileNetV2`).*

![Keras Sequential CNN Confusion Matrix](../results/figures/confusion_matrix_keras_cnn.png)
*Figure 5: Test-set confusion matrix for Candidate 1 across 1,000 cropped waste objects.*

![YOLOv8s Learning Curves](../results/figures/learning_curves_variant_b.png)
*Figure 6: Training and validation learning curves for Candidate 3 (`YOLOv8s` — Variant B).*

![Model Variant Comparison](../results/figures/variant_comparison.png)
*Figure 7: Side-by-side comparison of the two trained CCP candidates — Keras `Sequential` CNN (single-crop classification) vs. Ultralytics `YOLOv8s` (full-image multi-object detection) — and `YOLOv8s` per-class AP@0.5 across 725 test images.*

### 6.2 Per-Class Performance Breakdown

| Waste Class | Keras CNN Precision | Keras CNN Recall | Keras CNN F1 | Support (Crops) | `YOLOv8s` AP@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BIODEGRADABLE` | 0.9446 | 0.9708 | 0.9575 | 650 | **0.1829** |
| `CARDBOARD` | 0.6712 | 0.8448 | 0.7481 | 58 | 0.3797 |
| `GLASS` | 0.7701 | 0.7791 | 0.7746 | 86 | **0.6879** |
| `METAL` | 0.7115 | 0.6727 | 0.6916 | 55 | **0.6091** |
| `PAPER` | 0.8511 | 0.6061 | 0.7080 | 66 | 0.4316 |
| `PLASTIC` | 0.6575 | 0.5647 | 0.6076 | 85 | **0.2121** |

### 6.3 Failure-Case Analysis (`results/failures/variant_b/`)

Manual inspection of the saved failure cases in `results/failures/variant_b/` reveals three dominant error patterns:
1. **Dense `BIODEGRADABLE` label noise & class confusion:** In `failure_01_biodegradable1010_jpg.rf.c6e77.png`, a single `BIODEGRADABLE` ground-truth box produced 6 `PLASTIC` detections (`0.26–0.55`), reflecting visual ambiguity (glossy surfaces) and label-granularity mismatch.
2. **Partial misses in multi-object organic scenes:** In `failure_02_biodegradable1019_jpg.rf.8c9dc.png`, 3 `BIODEGRADABLE` ground-truth objects resulted in 1 `BIODEGRADABLE` (`0.403`) and 1 misclassified `PLASTIC` (`0.535`) box, lowering recall.
3. **Under-represented minority classes (`PLASTIC` AP@0.5 = `0.2121`):** Thin, translucent, or crumpled plastics blend into cluttered backgrounds and share texture cues with `GLASS` and shiny organic wrappers.

![Failure Case 1: Extra False-Positive Detections](../results/failures/variant_b/failure_01_biodegradable1010_jpg.rf.c6e77.png)
*Figure 8: Failure Case 1 (`biodegradable1010_jpg`) — 1 `BIODEGRADABLE` ground-truth box predicted as 6 `PLASTIC` boxes (`0.26–0.55`).*

![Failure Case 2: Class Confusion and Partial Miss](../results/failures/variant_b/failure_02_biodegradable1019_jpg.rf.8c9dc.png)
*Figure 9: Failure Case 2 (`biodegradable1019_jpg`) — 3 `BIODEGRADABLE` ground-truth boxes predicted as 1 `BIODEGRADABLE` and 1 `PLASTIC`.*

![Failure Case 3: Class Confusion](../results/failures/variant_b/failure_03_biodegradable1043_jpg.rf.a64b5.png)
*Figure 10: Failure Case 3 (`biodegradable1043_jpg`) — class confusion and partial miss on organic waste.*

### 6.4 End-to-End Application Verification

The selected `YOLOv8s` model was integrated into a Streamlit web application (`app/streamlit_app.py`) with confidence/IoU sliders, image upload, optional webcam input, and a transparent 6-class recycling rule table (`src/recycling_rules.py`). On a held-out sample image (`cardboard1145_jpg`), local CLI inference (`src/predict.py`) detected **`CARDBOARD` at `0.9526` confidence** and mapped it directly to **Dry Recyclables (Fiber) — Blue Bin**.

![Streamlit App Live Demo on Unseen Multi-Object Image](app_demo.jpg)
*Figure 11: Live Streamlit web application demo running Variant B (`YOLOv8s`) at `512×512`, `conf=0.25`, `IoU=0.50` on an unseen multi-object image (`papae_garbage.jpg`). The model localized all 4 crumpled paper balls—correctly predicting 3 as `PAPER` (`0.63`, `0.61`, `0.34`) and misclassifying 1 bright/reflective ball as `GLASS` (`0.41`), illustrating both working multi-object localization and real-world class confusion.*

---

## 7. Discussion

### 7.1 Justification Against Every Requirement

- **R1 (Multi-Object Localization):** Only `YOLOv8s` satisfies true single-pass multi-object localization and counting. The Keras `Sequential` CNN cannot localize items on its own.
- **R2 (Accuracy):** `YOLOv8s` meets our initial baseline threshold (`mAP@0.5 = 0.4172 ≥ 0.40`) with strong performance on rigid recyclables (`GLASS` `0.6879`, `METAL` `0.6091`). Its `Precision (0.5812)` is nearly double its `Recall (0.3084)` because dense ground-truth boxes inflate false negatives.
- **R3 (Real-Time Speed):** `YOLOv8s` (`20.79 ms/img`, `48.11 FPS`) easily beats the `≤ 150 ms` requirement and is **~4,222× faster** than the theoretical Sliding-Window CNN (`87.8 s/img`).
- **R4 (Size & Reproducibility):** At `21.46 MB`, `YOLOv8s` fits well inside the `≤ 50 MB` constraint and runs cleanly on local CPUs via PyTorch/Ultralytics.
- **R5 (Noisy Data Robustness):** Filtering images with `> 40` overlapping boxes and applying Mosaic/MixUp prevented the prediction collapse observed in our earlier un-tuned KerasCV experiment (`mAP@0.5 = 0.0000`).

### 7.2 Agreement and Disagreement with Published Research

- **Agrees with Sandler et al. [3] & Yang and Thung [2]:** Transfer learning with `MobileNetV2` achieved high accuracy (`87.2%`) rapidly (`156 s`) in a tiny `11.08 MB` footprint on clean single-object crops.
- **Agrees with Redmon et al. [5] & Proença and Simões [1]:** Single-shot detection (`YOLOv8s`) eliminated sliding-window redundancy by orders of magnitude while confirming that cluttered, imbalanced real-world waste scenes drop detection accuracy significantly relative to curated crop classification (`0.4172` mAP vs. `87.2%` crop accuracy).
- **Partially disagrees with ideal YOLO benchmarks [6]:** Published COCO benchmarks show much higher `mAP@0.5` for `YOLOv8s`, and `BIODEGRADABLE` had the *lowest* `YOLOv8s` AP@0.5 (`0.1829`) despite having **~60% of all training boxes**. This counter-intuitive drop occurs because `BIODEGRADABLE` annotations are fragmented into dozens of tiny overlapping boxes on single food clusters, penalizing IoU matching—whereas on single-crop classification (`Keras CNN`), `BIODEGRADABLE` achieved the *highest* F1 (`0.9575`).

---

## 8. Limitations and Risks

1. **Restricted Six-Class Scope & Misrouting Risk:** The system recognizes only six classes (`BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`). Hazardous or unlisted items (e.g., batteries, e-waste, medical waste) will either be ignored or misclassified into one of the six bins.
2. **Dataset Noise & Domain Gap:** Many training images are tight close-ups with inconsistent box granularity (up to 358 boxes/image). Real-world photos with harsh glare, heavy occlusion, crushed containers, or distant backgrounds degrade recall (`0.3084`), particularly for `PLASTIC` (`0.2121`) and `BIODEGRADABLE` (`0.1829`).
3. **Rule Variance & Privacy:** Disposal guidance depends on local municipal rules (included as an explicit disclaimer in the UI). Uploaded images are processed in-memory and never stored on disk.

---

## 9. Conclusion

This CCP evaluated three deep learning approaches for smart multi-object waste sorting under conflicting accuracy, speed, size, and data-quality constraints. While the TensorFlow/Keras `Sequential` CNN (`MobileNetV2`) excelled at single-crop classification (`87.2%` accuracy, `11.08 MB`), it lacks localization, and extending it via multi-scale sliding windows requires `87.8 s/image` (`0.0114 FPS`). **Ultralytics `YOLOv8s` (Variant B)** was selected for deployment because it delivers real-time multi-object localization (`20.79 ms/image`, `48.11 FPS`) within a compact `21.46 MB` checkpoint and `mAP@0.5 = 0.4172`, powering a working Streamlit sorting assistant. Future work should prioritize cleaning fragmented `BIODEGRADABLE` labels, incorporating real-world cluttered datasets (such as TACO [1]), and evaluating two-stage freeze/unfreeze transfer learning with higher-resolution `YOLOv8m`/`YOLO11` models.

---

## 10. References (IEEE Format)

*(Verify all bibliographic metadata/URLs before final PDF export as required by the course plagiarism policy.)*

[1] P. F. Proença and P. Simões, "TACO: Trash annotations in context for litter detection," *arXiv preprint arXiv:2003.06975*, 2020.

[2] M. Yang and G. Thung, "Classification of trash for recyclability status," *CS229 Project Report*, Stanford University, 2016.

[3] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, 2018, pp. 4510–4520.

[4] S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 28, 2015, pp. 91–99.

[5] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, 2016, pp. 779–788.

[6] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," *Ultralytics*, 2023. [Online]. Available: https://github.com/ultralytics/ultralytics

[7] Z. Zheng, P. Wang, W. Liu, J. Li, R. Ye, and D. Ren, "Distance-IoU loss: Faster and better learning for bounding box regression," in *Proc. AAAI Conf. Artif. Intell.*, vol. 34, no. 7, 2020, pp. 12993–13000.

[8] A. Bochkovskiy, C.-Y. Wang, and H.-Y. M. Liao, "YOLOv4: Optimal speed and accuracy of object detection," *arXiv preprint arXiv:2004.10934*, 2020.

[9] Material Identification, "Garbage Classification 3 Dataset (Version 2)," *Roboflow Universe*, 2022. [Online]. Available: https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2

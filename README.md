# Smart Garbage Detection & Sorting System (AI335 CCP)

An end-to-end **Deep Learning** multi-object waste detection and sorting system built for the **AI335 Deep Learning Theory Complex Computing Problem (CCP)** at **NASTP Institute of Information Technology (BSAI Fall 2024, Fall-2026)**.

The system detects waste items in unseen images (or live webcam frames) across **6 classes** (`BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`), counts detections per category, and maps each detected item to transparent recycling, composting, or disposal guidance via a **Streamlit** web application.

We compare three deep learning candidates backed by published research on the same stratified split (`seed=42`):
1. **TensorFlow/Keras `Sequential` CNN (`MobileNetV2` transfer learning)** — `87.2%` accuracy on single cropped boxes (`11.08 MB`, `84.82 ms/crop`)
2. **Sliding-Window CNN Detector (Lecture Cost Formula)** — `1,035` windows/image (`~87.8 s/image`, `0.0114 FPS`)
3. **Ultralytics `YOLOv8s` (Selected Final Model)** — real-time full-image multi-object detection (`20.79 ms/image`, `48.11 FPS`, `21.46 MB`, `mAP@0.5 = 0.4172`)

---

## Team responsibilities

| Member | Registration | Responsibility | Branch |
|---|---|---|---|
| Husnain Ali | F2024TF053 | Dataset & preprocessing | main |
| Bassam Bin Abid | F2024AI022 | Keras baseline & cost analysis | feature/keras-baseline |
| Rameel Faraz | F2024AI023 | YOLOv8s training & evaluation | feature/yolov8-evaluation |
| Muhammad Arham Kashif | F2024AI010 | App & documentation | feature/app-and-docs |

## Quick Start (Run Locally — No Training Required)

```bash
git clone <YOUR_REPOSITORY_URL> waste
cd waste
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

### CLI Single-Image Prediction
```bash
python -m src.predict --variant B --image path/to/waste_photo.jpg --output results/pred.jpg --image-size 512 --conf-threshold 0.25
```

---

## Project Links

- **Repository:** See the origin URL from `git remote get-url origin`.
- **Dataset (Google Drive):** https://drive.google.com/file/d/1R0s11Ibcm_XE3BxnDEju8G-tWXi8atSM/view?usp=sharing
- **Colab File & Trained Model (Google Drive):** https://drive.google.com/drive/folders/18fA79vSyFTH9H8QvXWh-R8G0vSZwdc_2?usp=sharing

---

## Integration

See [the team plan](report/TEAM_COMMIT_PLAN.md). The Keras baseline also requires TensorFlow. Only the trained B checkpoint is bundled.

## Dataset Source & Licence

- **Dataset:** `garbage-classification-3` (Version 2) — Roboflow Universe (`material-identification`)
- **URL:** https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2
- **Licence:** `CC BY 4.0`
- **Disclaimer:** Disposal advice is general guidance only; local municipal recycling rules always take precedence.

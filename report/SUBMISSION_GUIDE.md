# Semester Project Presentation & Submission Guide

Follow this exact sequence during your presentation slot:

---

## 1️⃣ Presentation Slides (PPTX)
- **File:** `report/Smart_Waste_Detection_Presentation.pptx` *(10 widescreen slides matching the app theme)*
- **Includes:** Title & Team Members, Problem & Conflicting Requirements, Dataset Audit & Stratified Split, 3 Deep Learning Candidates & Sliding-Window Cost Formula, Learning Curves, Quantitative Comparison Table + Chart, Failure Cases, Live App Demo Screenshot, Decision/Limitations, and Project Links.
- *(Tip: On **Slide 8**, paste your deployed Streamlit Cloud URL once live.)*

## 2️⃣ Demo Video *(You are recording this yourself)*
- Show uploading an unseen image, live bounding boxes, confidence/IoU sliders, per-class counts, recycling guidance table, and briefly demonstrate the Live Camera tab and Recycling Rules tab.

## 3️⃣ Live App Link (Streamlit Community Cloud — 2-minute deploy)
1. Go to **https://share.streamlit.io/** and sign in with GitHub (`HusnainQasid`).
2. Click **Create app → Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `HusnainQasid/Smart-Garbage-Detection-System`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
4. Click **Deploy!** (The repo already includes `models/variant_b_yolov8s.pt` and `requirements.txt`, so it runs immediately with zero training.)
5. Copy the generated `https://*.streamlit.app` URL and paste it onto **Slide 8** of your PPTX.

*(Note: If Streamlit Cloud raises an OpenCV `libGL.so.1` error during deployment, add a `packages.txt` file containing `libgl1` and `libglib2.0-0` to the repo root, or replace `opencv-python` with `opencv-python-headless`.)*

## 4️⃣ GitHub Link (Final, with Release Tag `v1.0`)
- **Repository:** https://github.com/HusnainQasid/Smart-Garbage-Detection-System
- **Release Tag `v1.0`:** https://github.com/HusnainQasid/Smart-Garbage-Detection-System/releases/tag/v1.0
- **Dataset (Google Drive):** https://drive.google.com/file/d/1R0s11Ibcm_XE3BxnDEju8G-tWXi8atSM/view?usp=sharing
- **Colab & Trained Weights (Google Drive):** https://drive.google.com/drive/folders/18fA79vSyFTH9H8QvXWh-R8G0vSZwdc_2?usp=sharing

## 5️⃣ Final Report (PDF, IEEE Style)
- **File:** `report/Final_Report_IEEE.pdf` *(two-column IEEE conference format, Roman numeral sections I–VII, Tables I–V, Figs. 1–6, 10 IEEE references)*
- *(Also available in Word format: `report/LeaderRegID_CCP_AI335_updated.docx`)*

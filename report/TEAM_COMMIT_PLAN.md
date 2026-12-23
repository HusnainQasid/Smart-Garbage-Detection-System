# Integration plan

| Member | Registration | Responsibility | Branch |
|---|---|---|---|
| Husnain Ali | F2024TF053 | Dataset & preprocessing | main |
| Bassam Bin Abid | F2024AI022 | Keras baseline & cost analysis | feature/keras-baseline |
| Rameel Faraz | F2024AI023 | YOLOv8s training & evaluation | feature/yolov8-evaluation |
| Muhammad Arham Kashif | F2024AI010 | App & documentation | feature/app-and-docs |

Start on main. Merge each subsequent branch by pull request in order, preserving all five commits. These are reconstructed stages from the supplied project.

## Husnain Ali / Dataset & preprocessing

1. Set up configuration, class labels and project dependencies
2. Add dataset attribution, download checks and labeled examples
3. Audit annotations, duplicate images and class balance
4. Add the reproducible stratified split and class distribution
5. Complete preprocessing, augmentation and YOLO dataset export

## Bassam Bin Abid / Keras baseline & cost analysis

1. Extract labeled crops from YOLO bounding boxes
2. Build the MobileNetV2 Sequential transfer learning classifier
3. Add Keras fitting, callbacks and diagnostic figures
4. Estimate the cost of multi-scale sliding windows
5. Integrate the Keras evaluation CLI and test metrics

## Rameel Faraz / YOLOv8s training & evaluation

1. Load YOLOv8n and YOLOv8s from variant configuration
2. Add YOLO training, histories and learning curves
3. Include the trained YOLOv8s checkpoint and model notes
4. Add held-out detector evaluation and test results
5. Compare variants and document detection failures

## Muhammad Arham Kashif / App & documentation

1. Map six waste classes to disposal guidance
2. Connect YOLO inference to annotations and waste counts
3. Add the Streamlit upload and camera interface
4. Document setup and include the consolidated notebook
5. Assemble the CCP reports, demo image and team plan

# Aerial Object Classification & Detection

This project solves the **Bird vs Drone** classification problem (and optional object detection)
using deep learning and deploys the best model with a Streamlit web app.

## 1. Project Structure

```text
aerial_object_project/
├── classification_dataset/           # <- put provided dataset here (train/valid/test)
├── object_detection_Dataset/         # <- put provided YOLO dataset here
├── models/
│   ├── best_custom_cnn.h5
│   ├── best_transfer_learning.h5
│   └── best_overall.h5               # <- copy of the best model for Streamlit
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── train_custom_cnn.py
│   ├── train_transfer_learning.py
│   ├── evaluate.py
│   └── utils/
│       ├── metrics_utils.py
│       └── plotting_utils.py
├── streamlit_app/
│   └── app.py
├── yolo/
│   ├── data.yaml
│   └── train_yolov8.py
├── requirements.txt
└── README.md
```

## 2. Setup

```bash
# 1. Create & activate venv (optional)
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

Copy your datasets into the project root with the exact folder names:

- `classification_dataset` (with `train/`, `valid/`, `test/` subfolders and `bird/`, `drone/` classes)
- `object_detection_Dataset` (YOLO format with `images/` and `labels/` splits)

## 3. Train Classification Models

```bash
# Custom CNN
python src/train_custom_cnn.py

# Transfer Learning (EfficientNetB0)
python src/train_transfer_learning.py
```

Both scripts will:

- Load train/validation images with augmentation
- Train the model with EarlyStopping and ModelCheckpoint
- Save the best weights in the `models/` directory
- Evaluate on the test set and save confusion matrix & metrics

After training, choose the better model and copy it as:

```bash
# Example (choose transfer learning model)
copy models\best_transfer_learning.h5 models\best_overall.h5
```

## 4. Evaluate Models

```bash
python src/evaluate.py
```

This script prints Accuracy, Precision, Recall, F1-score and shows the confusion matrix.

## 5. Train YOLOv8 (Optional, for Object Detection)

Make sure the `ultralytics` package is installed (already in requirements). Then run:

```bash
python yolo/train_yolov8.py
```

The `data.yaml` already points to `object_detection_Dataset`. 
It will train YOLOv8s and save weights under `yolo/runs/detect/...`.

## 6. Run Streamlit App

```bash
streamlit run streamlit_app/app.py
```

Features:

- Upload an image (JPG/PNG)
- Get **Bird / Drone** prediction with confidence
- See Grad-CAM style heatmap (which area model focused on)
- (Optional) Run YOLOv8 detection if detection weights are available

## 7. Technologies

- Python, TensorFlow / Keras
- Transfer Learning (EfficientNetB0)
- Data Augmentation
- Model Evaluation (Accuracy, Precision, Recall, F1-score)
- YOLOv8 (optional) for detection
- Streamlit for deployment

This project is structured and commented so that it is easy for reviewers to understand
your approach, experiments, and final deployment.

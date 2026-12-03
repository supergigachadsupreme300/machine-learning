# Toan-model — Hand Gesture Classifier (Landmark-based)

A model pipeline that **takes a hand gesture (landmarks extracted from a
picture) and returns the gesture label (answer)**.

Training data is landmark CSVs (MediaPipe hand landmarks) under `data/raw/`.
The current model was trained on landmark CSVs extracted from the repo-root
`data/train/` image dataset (12 classes, including `RIGHT_CLICK`).

## Classes (12)

`CLICK`, `RIGHT_CLICK`, `MOUSE_UP`, `MOUSE_DOWN`, `MOUSE_LEFT`, `MOUSE_RIGHT`,
`SCROLL_UP`, `SCROLL_DOWN`, `SCROLL_LEFT`, `SCROLL_RIGHT`, `ZOOM_IN`, `ZOOM_OUT`

Current model (random_forest): **98.6% test accuracy**, 5-fold CV 98.9% ± 0.3%.

## Data layout

```
Toan-model/data/
  raw/
    <CLASS>.csv          # one CSV per class: timestamp, gesture, 63 landmark coords
  raw_old_backup/        # local backup of pre-12-class CSVs (not committed)
```

Each CSV row is one captured hand: `timestamp, gesture, wrist_x, wrist_y, ...`.

### Extracting landmarks from images

To (re)build the CSVs from an image dataset:

```bash
cd Toan-model
python extract_landmarks.py --source ../data/train --dest data/raw
```

Requires `machine_learning/ui/models/hand_landmarker.task` (the UI downloads
it on first run if missing).

## Quick start

```bash
cd Toan-model
pip install -r requirements.txt

# Train on collected landmark data
python train.py

# (optional) cross-validation
python train.py --cv

# Predict from a landmark vector (JSON list of 63 floats)
python predict.py --landmarks "[0.1, 0.2, ...]"

# Predict from a CSV row
python predict.py --csv path/to/sample.csv

# Predict from an image (requires mediapipe)
python predict.py path/to/gesture.jpg

# Evaluate
python evaluate.py

# Live webcam inference (maps RIGHT_CLICK -> right_click action)
python live_camera.py
```

## Inference from Python

```python
from predict import predict_from_landmarks
result = predict_from_landmarks(landmarks_list_63)
print(result["label"], result["confidence"])
```

## Outputs

- `models/best.joblib` — trained model bundle (model + classes + config).
- `models/classes.json` — ordered class names.
- `reports/training_report.json` — metrics.
- `reports/confusion_matrix.png` — test confusion matrix.
- `reports/evaluation.json` — evaluation metrics.

## Model options

`--model-name`: `random_forest` (default), `svm`, `knn`, `gradient_boosting`,
`mlp`, `logistic`.

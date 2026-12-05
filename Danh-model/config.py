"""Configuration for the Danh-model SVM static hand gesture recognition pipeline."""

from pathlib import Path

# Base paths
MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parent

DATA_DIR = REPO_ROOT / "data"
SPLIT_DATA_DIR = DATA_DIR / "split"
TRAIN_DIR = SPLIT_DATA_DIR / "train"
VAL_DIR = SPLIT_DATA_DIR / "val"
TEST_DIR = SPLIT_DATA_DIR / "test"

HAND_LANDMARKER_TASK = (
    REPO_ROOT / "machine_learning" / "ui" / "models" / "hand_landmarker.task"
)

MODELS_DIR = MODULE_DIR / "models"
REPORTS_DIR = MODULE_DIR / "reports"

# Saved artifact paths
FEATURES_FILES = {
    "train": MODELS_DIR / "features_train.npz",
    "val": MODELS_DIR / "features_val.npz",
    "test": MODELS_DIR / "features_test.npz",
}
EXTRACTION_MANIFEST_FILE = MODELS_DIR / "extraction_manifest.json"
EXTRACTION_REPORT_FILE = REPORTS_DIR / "feature_extraction_summary.json"
BEST_MODEL_FILE = MODELS_DIR / "best_svm_pipeline.joblib"
CLASSES_FILE = MODELS_DIR / "classes.json"
METADATA_FILE = MODELS_DIR / "metadata.json"
CV_RESULTS_FILE = REPORTS_DIR / "cv_results.csv"
TUNING_SUMMARY_FILE = REPORTS_DIR / "tuning_summary.json"

# Fixed 12 gesture classes (alphabetical order matching data/split folders)
CLASSES = [
    "CLICK",
    "MOUSE_DOWN",
    "MOUSE_LEFT",
    "MOUSE_RIGHT",
    "MOUSE_UP",
    "RIGHT_CLICK",
    "SCROLL_DOWN",
    "SCROLL_LEFT",
    "SCROLL_RIGHT",
    "SCROLL_UP",
    "ZOOM_IN",
    "ZOOM_OUT",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Reproducibility & MediaPipe settings
RANDOM_SEED = 42
NUM_LANDMARKS = 21
NUM_COORDS = 3
FEATURE_DIM = NUM_LANDMARKS * NUM_COORDS  # 63 features

MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# SVM hyperparameter search space (RBF kernel wrapped in CalibratedClassifierCV)
SVM_PARAM_GRID = {
    "svm__estimator__C": [0.1, 1.0, 10.0, 100.0],
    "svm__estimator__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    "svm__estimator__class_weight": [None, "balanced"],
}
CV_FOLDS = 5
CALIBRATION_CV_FOLDS = 5

# Real-time inference & cursor control stabilization defaults
DEFAULT_CONFIDENCE_THRESHOLD = 0.70
DEFAULT_MIN_CONFIDENCE = DEFAULT_CONFIDENCE_THRESHOLD
DEFAULT_SMOOTHING_WINDOW = 3
DEFAULT_RELEASE_FRAMES = 2
DEFAULT_CURSOR_SPEED_PX_PER_S = 450.0
DEFAULT_MAX_DT_S = 0.1
DEFAULT_INVERT_HORIZONTAL = False

# Phase 17-18 & symmetric CLICK tilt: Controlled wrist-tilt robustness & RBF OOD kernel similarity guard
ZOOM_IN_TILT_AUGMENT_ANGLES: tuple[float, ...] = (-50.0, -35.0, -20.0, 20.0, 35.0, 50.0)
ZOOM_OUT_TILT_AUGMENT_ANGLES: tuple[float, ...] = (-45.0, -30.0, -15.0, 15.0, 30.0, 45.0)
CLICK_TILT_AUGMENT_ANGLES: tuple[float, ...] = (-45.0, -30.0, -15.0, 15.0, 30.0, 45.0)
DEFAULT_OOD_MIN_KERNEL_SIMILARITY = 0.30

# Feature extraction quality guardrails
# Phase 1 dataset audit showed ~20.5% hand-detection failure on val (mostly downward gestures).
# Warn above 25%, abort extraction above 50% (indicates broken input/model/camera).
EXTRACTION_WARNING_FAILURE_RATE = 0.25
DEFAULT_MAX_EXTRACTION_FAILURE_RATE = 0.50
MAX_FAILED_FILE_DETAILS = 500

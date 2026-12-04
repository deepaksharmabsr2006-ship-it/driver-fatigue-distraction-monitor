"""
Machine Learning Pipeline for Driver Fatigue & Distraction Classification.

Supports:
- Extracting 37-dimensional sliding-window temporal features from labeled videos
- Training Random Forest (RF) or Support Vector Machine (SVM with RBF kernel + StandardScaler)
- Model saving and loading via joblib
- Genuine dataset inspection and evaluation reporting (never fabricates metrics)
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd

from src.face_detection import FaceDetectorLandmarker
from src.feature_extraction import FrameFeatures
from src.windowing import WINDOW_FEATURE_NAMES, aggregate_window


@dataclass
class DatasetStatus:
    raw_datasets: List[str]
    processed_datasets: List[str]
    total_processed_samples: int
    class_distribution: Dict[str, int]


@dataclass
class ModelEvaluationMetrics:
    model_type: str
    trained_at: str
    num_train_samples: int
    num_test_samples: int
    class_names: List[str]
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    confusion_matrix: List[List[int]]
    classification_report_text: str
    model_path: str


def inspect_datasets(data_dir: Path) -> DatasetStatus:
    """Inspect real raw and processed datasets present under data/."""
    raw_dir = Path(data_dir) / "raw"
    proc_dir = Path(data_dir) / "processed"

    raw_datasets: List[str] = []
    if raw_dir.exists():
        for d in sorted(raw_dir.iterdir()):
            if d.is_dir():
                raw_datasets.append(d.name)

    processed_datasets: List[str] = []
    total_samples = 0
    class_dist: Dict[str, int] = {}

    if proc_dir.exists():
        for feat_file in sorted(proc_dir.glob("*_features.npy")):
            name = feat_file.name.replace("_features.npy", "")
            labels_file = proc_dir / f"{name}_labels.csv"
            if labels_file.exists():
                processed_datasets.append(name)
                try:
                    df = pd.read_csv(labels_file)
                    total_samples += len(df)
                    for lbl, cnt in df["label"].value_counts().items():
                        key = str(lbl)
                        class_dist[key] = class_dist.get(key, 0) + int(cnt)
                except Exception:
                    pass

    return DatasetStatus(
        raw_datasets=raw_datasets,
        processed_datasets=processed_datasets,
        total_processed_samples=total_samples,
        class_distribution=class_dist,
    )


def extract_features_from_video_folder(
    videos_dir: Path,
    landmarker_path: Path,
    output_dir: Path,
    dataset_name: str,
    window_sec: float = 3.5,
    stride_sec: float = 1.0,
) -> Tuple[Path, Path, int]:
    """
    Extract 37-dim temporal window features from labeled videos in `videos_dir`.
    Filename prefix before first underscore determines label (e.g., `drowsy_01.mp4` -> `Drowsy`,
    `alert_01.mp4` -> `Alert`, `distracted_01.mp4` -> `Distracted`).
    """
    videos_dir = Path(videos_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_files = [
        p for p in sorted(videos_dir.iterdir())
        if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")
    ]
    if not video_files:
        raise FileNotFoundError(f"No video files found in {videos_dir}")

    all_windows: List[np.ndarray] = []
    all_labels: List[str] = []

    with FaceDetectorLandmarker(landmarker_path, running_mode="VIDEO") as extractor:
        for vpath in video_files:
            raw_label = vpath.stem.split("_")[0].strip().lower()
            if raw_label in ("alert", "normal", "awake"):
                label = "Alert"
            elif raw_label in ("drowsy", "fatigue", "sleepy", "yawn"):
                label = "Drowsy"
            elif raw_label in ("distracted", "phone", "inattentive"):
                label = "Distracted"
            else:
                label = raw_label.capitalize()

            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                continue
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 1.0 or fps > 120.0:
                fps = 25.0

            frame_feats: List[FrameFeatures] = []
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = int(idx * (1000.0 / fps))
                frame_feats.append(
                    extractor.extract(frame, timestamp_ms=ts_ms, return_landmarks=False)
                )
                idx += 1
            cap.release()

            win_len = max(5, int(window_sec * fps))
            stride = max(1, int(stride_sec * fps))
            if len(frame_feats) < win_len:
                continue

            for start in range(0, len(frame_feats) - win_len + 1, stride):
                win = frame_feats[start : start + win_len]
                vec = aggregate_window(win, window_duration_sec=window_sec)
                all_windows.append(vec)
                all_labels.append(label)

    if not all_windows:
        raise RuntimeError(
            "No valid feature windows extracted. Ensure videos are at least 3.5 seconds long."
        )

    X = np.vstack(all_windows)
    feats_path = output_dir / f"{dataset_name}_features.npy"
    labels_path = output_dir / f"{dataset_name}_labels.csv"
    np.save(feats_path, X)

    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "label"])
        for i, lbl in enumerate(all_labels):
            writer.writerow([i, lbl])

    return feats_path, labels_path, len(all_labels)


def load_processed_datasets(processed_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load and concatenate all *_features.npy and *_labels.csv pairs."""
    processed_dir = Path(processed_dir)
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed dataset directory does not exist: {processed_dir}")

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    for feat_file in sorted(processed_dir.glob("*_features.npy")):
        name = feat_file.name.replace("_features.npy", "")
        labels_file = processed_dir / f"{name}_labels.csv"
        if not labels_file.exists():
            continue
        X = np.load(feat_file)
        df = pd.read_csv(labels_file)
        if len(X) != len(df):
            continue
        X_list.append(X)
        y_list.append(df["label"].astype(str).values)

    if not X_list:
        raise FileNotFoundError(
            "No processed datasets (*_features.npy + *_labels.csv) found in data/processed/."
        )

    return np.vstack(X_list), np.concatenate(y_list)


def build_classifier_pipeline(model_type: str = "rf"):
    """
    Create a Scikit-Learn Pipeline for Random Forest or RBF SVM.
    Falls back cleanly to pure-NumPy implementation if OS Application Control blocks SciPy/Sklearn DLLs.
    """
    kind = model_type.lower().strip()
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        if kind in ("rf", "random_forest", "random forest"):
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=14,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            )
            return Pipeline([("scaler", StandardScaler()), ("clf", clf)]), "Random Forest (Scikit-Learn)"
        elif kind in ("svm", "svc"):
            clf = SVC(
                kernel="rbf",
                C=2.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=42,
            )
            return Pipeline([("scaler", StandardScaler()), ("clf", clf)]), "SVM (RBF, Scikit-Learn)"
        else:
            raise ValueError(f"Unsupported model type: {model_type}. Choose 'rf' or 'svm'.")
    except (ImportError, OSError):
        from src.ml_numpy_fallback import NumpyRandomForestPipeline, NumpyRBFSVMPipeline

        if kind in ("rf", "random_forest", "random forest"):
            return NumpyRandomForestPipeline(n_estimators=40, max_depth=10), "Random Forest (NumPy Engine)"
        elif kind in ("svm", "svc"):
            return NumpyRBFSVMPipeline(C=2.0), "SVM (RBF, NumPy Engine)"
        else:
            raise ValueError(f"Unsupported model type: {model_type}. Choose 'rf' or 'svm'.")


def train_and_evaluate(
    processed_dir: Path,
    model_output_path: Path,
    model_type: str = "rf",
    test_size: float = 0.2,
) -> ModelEvaluationMetrics:
    """
    Train Random Forest or SVM on real processed datasets, evaluate on a held-out split,
    save the model bundle and real evaluation metrics JSON, and return the metrics.
    """
    X, y = load_processed_datasets(processed_dir)
    unique_classes = sorted(set(y))
    if len(unique_classes) < 2:
        raise ValueError(
            f"Need at least 2 distinct classes to train a classifier; found: {unique_classes}"
        )

    pipeline, model_name = build_classifier_pipeline(model_type)

    try:
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
        )
        from sklearn.model_selection import train_test_split

        stratify = y if min(np.bincount(pd.Categorical(y).codes)) >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=unique_classes).tolist()
        report_txt = classification_report(y_test, y_pred, labels=unique_classes, zero_division=0)
    except (ImportError, OSError):
        from src.ml_numpy_fallback import compute_metrics_np, train_test_split_np

        X_train, X_test, y_train, y_test = train_test_split_np(
            X, y, test_size=test_size, random_state=42
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc, prec, rec, f1, cm, report_txt = compute_metrics_np(y_test, y_pred, unique_classes)

    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    model_output_path = Path(model_output_path)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = ModelEvaluationMetrics(
        model_type=model_name,
        trained_at=trained_at,
        num_train_samples=int(len(X_train)),
        num_test_samples=int(len(X_test)),
        class_names=unique_classes,
        accuracy=round(acc, 4),
        precision_macro=round(prec, 4),
        recall_macro=round(rec, 4),
        f1_macro=round(f1, 4),
        confusion_matrix=cm,
        classification_report_text=report_txt,
        model_path=str(model_output_path),
    )

    bundle = {
        "pipeline": pipeline,
        "class_names": unique_classes,
        "feature_names": WINDOW_FEATURE_NAMES,
        "model_type": model_name,
        "trained_at": trained_at,
        "evaluation": asdict(metrics),
    }
    joblib.dump(bundle, model_output_path)

    eval_json_path = model_output_path.with_suffix(".metrics.json")
    eval_json_path.write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")

    return metrics


def load_trained_model(model_path: Path) -> Optional[dict]:
    """Load a trained model bundle if it exists and is valid; otherwise return None."""
    model_path = Path(model_path)
    if not model_path.is_file():
        return None
    try:
        bundle = joblib.load(model_path)
        if isinstance(bundle, dict) and ("pipeline" in bundle or "model" in bundle):
            return bundle
    except Exception:
        return None
    return None

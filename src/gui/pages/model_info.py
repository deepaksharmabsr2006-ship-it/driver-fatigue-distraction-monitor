"""
Page 6: Model & Dataset Information
Honest, transparent status of the ML pipeline, trained model bundle, datasets in data/,
dataset integration instructions, feature extraction trigger, RF/SVM training & evaluation.
Never pretends a trained model or metrics exist when none have been trained/evaluated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.ml_pipeline import (
    extract_features_from_video_folder,
    inspect_datasets,
    load_trained_model,
    train_and_evaluate,
)


class _TrainingWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, processed_dir: Path, model_path: Path, model_type: str) -> None:
        super().__init__()
        self.processed_dir = processed_dir
        self.model_path = model_path
        self.model_type = model_type

    def run(self) -> None:
        try:
            metrics = train_and_evaluate(
                self.processed_dir,
                self.model_path,
                model_type=self.model_type,
            )
            from dataclasses import asdict
            self.finished_ok.emit(asdict(metrics))
        except Exception as exc:
            self.failed.emit(str(exc))


class _ExtractWorker(QThread):
    finished_ok = Signal(str, int)
    failed = Signal(str)

    def __init__(self, videos_dir: Path, landmarker_path: Path, output_dir: Path, name: str) -> None:
        super().__init__()
        self.videos_dir = videos_dir
        self.landmarker_path = landmarker_path
        self.output_dir = output_dir
        self.name = name

    def run(self) -> None:
        try:
            feats_path, _labels_path, count = extract_features_from_video_folder(
                self.videos_dir,
                self.landmarker_path,
                self.output_dir,
                self.name,
            )
            self.finished_ok.emit(str(feats_path), count)
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelInfoPage(QWidget):
    model_updated = Signal()

    def __init__(
        self,
        data_dir: Path,
        model_path: Path,
        landmarker_path: Path,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.data_dir = Path(data_dir)
        self.model_path = Path(model_path)
        self.landmarker_path = Path(landmarker_path)
        self._train_worker: Optional[_TrainingWorker] = None
        self._extract_worker: Optional[_ExtractWorker] = None
        self._build_ui()
        self.refresh_info()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(12)

        # 1. Active Detection & Model Status
        status_card = QFrame()
        status_card.setProperty("card", True)
        s_layout = QVBoxLayout(status_card)
        s_layout.setContentsMargins(16, 14, 16, 14)
        s_layout.setSpacing(6)

        t1 = QLabel("Model & Detection Baseline Status")
        t1.setProperty("cardTitle", True)
        self.lbl_landmarker = QLabel()
        self.lbl_model_status = QLabel()
        self.lbl_model_status.setStyleSheet("font-weight: 700;")
        self.lbl_model_status.setWordWrap(True)
        s_layout.addWidget(t1)
        s_layout.addWidget(self.lbl_landmarker)
        s_layout.addWidget(self.lbl_model_status)
        layout.addWidget(status_card)

        # 2. Dataset Inspection & Feature Extraction
        ds_card = QFrame()
        ds_card.setProperty("card", True)
        d_layout = QVBoxLayout(ds_card)
        d_layout.setContentsMargins(16, 14, 16, 14)
        d_layout.setSpacing(8)

        t2 = QLabel("Datasets & Feature Extraction")
        t2.setProperty("cardTitle", True)
        self.lbl_dataset_status = QLabel()
        self.lbl_dataset_status.setWordWrap(True)

        ds_btns = QHBoxLayout()
        self.btn_refresh = QPushButton("🔄 Refresh Status")
        self.btn_refresh.setProperty("secondaryBtn", True)
        self.btn_refresh.clicked.connect(self.refresh_info)

        self.btn_extract = QPushButton("📂 Extract Features from Video Folder...")
        self.btn_extract.setProperty("secondaryBtn", True)
        self.btn_extract.clicked.connect(self._extract_from_folder)
        ds_btns.addWidget(self.btn_refresh)
        ds_btns.addWidget(self.btn_extract)
        ds_btns.addStretch(1)

        d_layout.addWidget(t2)
        d_layout.addWidget(self.lbl_dataset_status)
        d_layout.addLayout(ds_btns)
        layout.addWidget(ds_card)

        # 3. Train & Evaluate ML Classifier
        train_card = QFrame()
        train_card.setProperty("card", True)
        tr_layout = QVBoxLayout(train_card)
        tr_layout.setContentsMargins(16, 14, 16, 14)
        tr_layout.setSpacing(8)

        t3 = QLabel("Train & Evaluate Scikit-Learn Classifier")
        t3.setProperty("cardTitle", True)
        tr_layout.addWidget(t3)

        row = QHBoxLayout()
        row.addWidget(QLabel("Algorithm:"))
        self.cmb_algo = QComboBox()
        self.cmb_algo.addItem("Random Forest (200 trees, balanced)", "rf")
        self.cmb_algo.addItem("SVM (RBF Kernel + StandardScaler)", "svm")
        row.addWidget(self.cmb_algo)

        self.btn_train = QPushButton("🧠 Train & Evaluate on Processed Dataset")
        self.btn_train.setProperty("primaryBtn", True)
        self.btn_train.clicked.connect(self._start_training)
        row.addWidget(self.btn_train)
        row.addStretch(1)
        tr_layout.addLayout(row)

        self.lbl_train_msg = QLabel("")
        self.lbl_train_msg.setProperty("muted", True)
        self.lbl_train_msg.setWordWrap(True)
        tr_layout.addWidget(self.lbl_train_msg)

        self.metrics_box = QPlainTextEdit()
        self.metrics_box.setReadOnly(True)
        self.metrics_box.setMinimumHeight(200)
        tr_layout.addWidget(self.metrics_box)
        layout.addWidget(train_card)

        # 4. Dataset Integration Instructions
        inst_card = QFrame()
        inst_card.setProperty("card", True)
        i_layout = QVBoxLayout(inst_card)
        i_layout.setContentsMargins(16, 14, 16, 14)
        i_layout.setSpacing(6)
        t4 = QLabel("Dataset Integration Instructions")
        t4.setProperty("cardTitle", True)
        instructions = QLabel(
            "1. Video Dataset Method (Recommended): Place labeled MP4/AVI clips (at least 4s long) in a folder "
            "named by prefix: alert_01.mp4, drowsy_01.mp4, distracted_01.mp4.\n"
            "2. Click 'Extract Features from Video Folder...' above to compute 37-dimensional temporal feature windows "
            "and save *_features.npy + *_labels.csv into data/processed/.\n"
            "3. Supported Benchmark Datasets: Kaggle Driver Monitoring System (DMS) and tyty28 DMD (loaders provided in src/dataset.py).\n"
            "4. Once processed features are in data/processed/, choose Random Forest or SVM and click "
            "'Train & Evaluate'. Only genuine post-evaluation metrics are displayed."
        )
        instructions.setWordWrap(True)
        i_layout.addWidget(t4)
        i_layout.addWidget(instructions)
        layout.addWidget(inst_card)

        layout.addStretch(1)
        scroll.setWidget(container)
        outer.addWidget(scroll)

    def refresh_info(self) -> None:
        lm_exists = self.landmarker_path.exists()
        self.lbl_landmarker.setText(
            f"MediaPipe FaceLandmarker: {'Ready (' + str(self.landmarker_path.name) + ')' if lm_exists else 'MISSING: ' + str(self.landmarker_path)}"
        )

        bundle = load_trained_model(self.model_path)
        if bundle is None:
            self.lbl_model_status.setText(
                "Trained ML Classifier: Not Present — Application is running on the verified Rule-Based Temporal Baseline "
                "(EAR, Blink/Microsleep timing, PERCLOS, MAR Yawn, and 3D Head-Pose Distraction)."
            )
        else:
            mtype = bundle.get("model_type", "Trained Classifier")
            trained_at = bundle.get("trained_at", "Unknown")
            classes = ", ".join(str(c) for c in bundle.get("class_names", []))
            self.lbl_model_status.setText(
                f"Trained ML Classifier Loaded: {mtype} | Trained: {trained_at} | Classes: [{classes}]"
            )

        ds = inspect_datasets(self.data_dir)
        raw_str = ", ".join(ds.raw_datasets) if ds.raw_datasets else "None"
        proc_str = ", ".join(ds.processed_datasets) if ds.processed_datasets else "None"
        dist_str = ", ".join(f"{k}: {v}" for k, v in ds.class_distribution.items()) if ds.class_distribution else "None"
        self.lbl_dataset_status.setText(
            f"Raw Folders (data/raw/): {raw_str}\n"
            f"Processed Datasets (data/processed/): {proc_str}\n"
            f"Total Processed Windows: {ds.total_processed_samples}  |  Class Distribution: {dist_str}"
        )
        self.btn_train.setEnabled(ds.total_processed_samples > 0)

        # Display real evaluation metrics ONLY if a real .metrics.json exists
        metrics_path = self.model_path.with_suffix(".metrics.json")
        if bundle is not None and metrics_path.exists():
            try:
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
                self._display_metrics(m)
            except Exception:
                self.metrics_box.setPlainText("Trained model found, but no evaluation metrics file was present.")
        else:
            self.metrics_box.setPlainText(
                "No evaluation metrics available.\n"
                "No trained dataset/model evaluation has been executed yet.\n"
                "The application honestly uses the Rule-Based Temporal Baseline until you extract features and train a model."
            )

    def _display_metrics(self, m: dict) -> None:
        lines = [
            f"Model Type      : {m.get('model_type')}",
            f"Evaluated At    : {m.get('trained_at')}",
            f"Train / Test    : {m.get('num_train_samples')} / {m.get('num_test_samples')} windows",
            f"Classes         : {', '.join(m.get('class_names', []))}",
            f"Accuracy        : {m.get('accuracy', 0.0) * 100:.2f}%",
            f"Precision (Mac) : {m.get('precision_macro', 0.0) * 100:.2f}%",
            f"Recall (Mac)    : {m.get('recall_macro', 0.0) * 100:.2f}%",
            f"F1-Score (Mac)  : {m.get('f1_macro', 0.0) * 100:.2f}%",
            "",
            "Confusion Matrix:",
            str(m.get("confusion_matrix")),
            "",
            "Classification Report:",
            str(m.get("classification_report_text", "")),
        ]
        self.metrics_box.setPlainText("\n".join(lines))

    def _extract_from_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Folder Containing Labeled Videos", str(self.data_dir / "raw")
        )
        if not folder:
            return
        vdir = Path(folder)
        self.btn_extract.setEnabled(False)
        self.lbl_train_msg.setText(f"Extracting facial features from {vdir}...")
        self._extract_worker = _ExtractWorker(
            vdir,
            self.landmarker_path,
            self.data_dir / "processed",
            vdir.name,
        )
        self._extract_worker.finished_ok.connect(self._on_extract_done)
        self._extract_worker.failed.connect(self._on_worker_err)
        self._extract_worker.start()

    def _on_extract_done(self, feats_path: str, count: int) -> None:
        self.btn_extract.setEnabled(True)
        self.lbl_train_msg.setText(f"Extracted {count} feature windows -> {feats_path}")
        self.refresh_info()

    def _start_training(self) -> None:
        algo = self.cmb_algo.currentData()
        self.btn_train.setEnabled(False)
        self.lbl_train_msg.setText("Training and evaluating classifier on processed dataset...")
        self._train_worker = _TrainingWorker(
            self.data_dir / "processed",
            self.model_path,
            algo,
        )
        self._train_worker.finished_ok.connect(self._on_train_done)
        self._train_worker.failed.connect(self._on_worker_err)
        self._train_worker.start()

    def _on_train_done(self, metrics: dict) -> None:
        self.btn_train.setEnabled(True)
        self.lbl_train_msg.setText(f"Training complete. Model saved to {metrics.get('model_path')}")
        self.refresh_info()
        self.model_updated.emit()

    def _on_worker_err(self, err: str) -> None:
        self.btn_extract.setEnabled(True)
        self.btn_train.setEnabled(True)
        self.lbl_train_msg.setText(f"Operation failed: {err}")
        QMessageBox.warning(self, "ML Pipeline Error", err)

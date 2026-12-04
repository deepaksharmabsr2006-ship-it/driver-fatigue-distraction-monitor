import os
import cv2
import numpy as np
from typing import List, Tuple
from .features import FacialFeatureExtractor
from .windowing import aggregate_window

# -----------------------------------------------------------------------------
# Helper utilities
# -----------------------------------------------------------------------------

def sample_frames(cap: cv2.VideoCapture, step: int = 3) -> List[np.ndarray]:
    """Sample every ``step``-th frame from ``cap``.

    Returns a list of BGR frames (as ``np.ndarray``). The video is rewound to the start
    after sampling.
    """
    frames: List[np.ndarray] = []
    idx = 0
    while True:
        ret = cap.read()[0]
        if not ret:
            break
        if idx % step == 0:
            # read returns (bool, frame); we already got bool; need frame separately
            _, frame = cap.read()
            if frame is None:
                break
            frames.append(frame)
        else:
            # discard frame
            cap.grab()
        idx += 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind for possible reuse
    return frames


def process_video(video_path: str, extractor: FacialFeatureExtractor, window_sec: float = 3.5, stride_sec: float = 1.0) -> Tuple[np.ndarray, List[int]]:
    """Extract features from a video and return windowed feature matrix.

    Parameters
    ----------
    video_path: str
        Path to a video file readable by OpenCV.
    extractor: FacialFeatureExtractor
        Already‑initialised extractor (model path and mode).
    window_sec: float, default 3.5
        Length of each sliding window in seconds.
    stride_sec: float, default 1.0
        Stride between windows.

    Returns
    -------
    features: np.ndarray, shape (n_windows, feature_dim)
        Aggregated feature vectors.
    timestamps: List[int]
        Starting frame index for each window (useful for debugging).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Collect per‑frame feature dicts
    frame_features = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Extract facial landmarks and compute geometric metrics
        feats = extractor.extract(frame)
        frame_features.append(feats)
    cap.release()
    if not frame_features:
        raise ValueError(f"No frames extracted from {video_path}")
    # Convert list of dicts to a list of vectors (same order as windowing expects)
    # ``extract`` returns a dict with keys: ear, mar, pitch, yaw, roll, etc.
    # We'll build a flat list of numeric values in a deterministic order.
    keys = sorted(frame_features[0].keys())
    vectors = [np.array([f[k] for k in keys], dtype=np.float32) for f in frame_features]
    # Sliding window aggregation
    win_len = int(window_sec * fps)
    stride = int(stride_sec * fps)
    windows = []
    timestamps = []
    for start in range(0, len(vectors) - win_len + 1, stride):
        window = vectors[start : start + win_len]
        agg = aggregate_window(window)
        windows.append(agg)
        timestamps.append(start)
    if not windows:
        raise ValueError(f"Video {video_path} too short for window size {window_sec}s")
    return np.vstack(windows), timestamps


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def run_pipeline(project_root: str, model_path: str, dataset_name: str, videos_dir: str, output_dir: str, split: str = "train"):
    """End‑to‑end feature extraction pipeline for a single dataset.

    ``project_root`` – root of the driver‑fatigue‑monitor project.
    ``model_path`` – MediaPipe face‑landmarker ``.task`` file.
    ``dataset_name`` – identifier used for output filenames.
    ``videos_dir`` – directory containing raw video files for the split.
    ``output_dir`` – directory where ``<dataset_name>_features.npy`` and ``<dataset_name>_labels.csv`` are saved.
    """
    extractor = FacialFeatureExtractor(model_path, mode="VIDEO")
    ensure_dir(output_dir)
    feature_list = []
    label_list = []
    # Simple convention: each video filename encodes its label as the part before the first underscore.
    # e.g. ``drowsy_001.mp4`` → label "drowsy".
    for fname in os.listdir(videos_dir):
        if not fname.lower().endswith(('.mp4', '.avi', '.mov')):
            continue
        video_path = os.path.join(videos_dir, fname)
        try:
            feats, _ = process_video(video_path, extractor)
        except Exception as e:
            print(f"[WARN] Skipping {video_path}: {e}")
            continue
        feature_list.append(feats)
        # Derive label from filename – fallback to "unknown"
        label = fname.split('_')[0]
        label_list.extend([label] * feats.shape[0])
    if not feature_list:
        raise RuntimeError("No features extracted – check video directory.")
    X = np.concatenate(feature_list, axis=0)
    # Save features as .npy
    feats_path = os.path.join(output_dir, f"{dataset_name}_features.npy")
    np.save(feats_path, X)
    # Save labels CSV (two columns: idx, label)
    labels_path = os.path.join(output_dir, f"{dataset_name}_labels.csv")
    with open(labels_path, "w", newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["index", "label"])
        for i, lab in enumerate(label_list):
            writer.writerow([i, lab])
    print(f"Pipeline completed for {dataset_name}. Features: {feats_path}, Labels: {labels_path}")

if __name__ == "__main__":
    # Example usage; real paths are injected by the user or a higher‑level script.
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "face_landmarker.task")
    DATASET = "example"
    VIDEOS_DIR = os.path.join(PROJECT_ROOT, "data", "raw", DATASET)
    OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
    run_pipeline(PROJECT_ROOT, MODEL_PATH, DATASET, VIDEOS_DIR, OUT_DIR)

import os
import cv2
import numpy as np
import joblib
from .features import FacialFeatureExtractor
from .windowing import aggregate_window

def process_video(video_path: str, extractor: FacialFeatureExtractor, window_sec: float = 3.5, stride_sec: float = 1.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_features = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        feats = extractor.extract(frame)
        frame_features.append(feats)
    cap.release()
    if not frame_features:
        raise ValueError("No frames extracted")
    # Convert dicts to vectors
    keys = sorted(frame_features[0].keys())
    vectors = [np.array([f[k] for k in keys], dtype=np.float32) for f in frame_features]
    win_len = int(window_sec * fps)
    stride = int(stride_sec * fps)
    windows = []
    for start in range(0, len(vectors) - win_len + 1, stride):
        window = vectors[start:start+win_len]
        windows.append(aggregate_window(window))
    if not windows:
        raise ValueError("Video too short for given window size")
    return np.vstack(windows)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run driver fatigue inference on a video")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--model", default=None, help="Path to trained model .pkl (default: project/models/fatigue_classifier.pkl)")
    parser.add_argument("--landmark", default=None, help="Path to MediaPipe face_landmarker.task model (default: project/models/face_landmarker.task)")
    args = parser.parse_args()

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_path = args.model or os.path.join(project_root, "models", "fatigue_classifier.pkl")
    landmark_path = args.landmark or os.path.join(project_root, "models", "face_landmarker.task")

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.isfile(landmark_path):
        raise FileNotFoundError(f"Landmark model not found: {landmark_path}")

    # Load model and class map
    bundle = joblib.load(model_path)
    model = bundle["model"]
    class_to_idx = bundle["class_to_idx"]
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    extractor = FacialFeatureExtractor(landmark_path, mode="VIDEO")
    X = process_video(args.video, extractor)
    preds = model.predict(X)
    pred_names = [idx_to_class[p] for p in preds]
    for i, label in enumerate(pred_names):
        print(f"Window {i}: {label}")

if __name__ == "__main__":
    main()

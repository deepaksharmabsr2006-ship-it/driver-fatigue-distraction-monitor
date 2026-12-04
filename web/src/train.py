import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
os.makedirs(MODEL_DIR, exist_ok=True)

def load_dataset(dataset_name: str):
    feats_path = os.path.join(DATA_ROOT, f"{dataset_name}_features.npy")
    labels_path = os.path.join(DATA_ROOT, f"{dataset_name}_labels.csv")
    if not os.path.isfile(feats_path) or not os.path.isfile(labels_path):
        raise FileNotFoundError(f"Features or labels not found for {dataset_name}")
    X = np.load(feats_path)
    df_labels = pd.read_csv(labels_path)
    y = df_labels['label'].values
    return X, y

def encode_labels(y):
    # simple string to integer mapping
    classes = sorted(set(y))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_enc = np.array([class_to_idx[c] for c in y], dtype=int)
    return y_enc, class_to_idx

def train_classifier(X, y, classifier='rf'):
    if classifier == 'rf':
        model = RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, random_state=42)
    elif classifier == 'gb':
        model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
    else:
        raise ValueError("Unsupported classifier")
    model.fit(X, y)
    return model

def evaluate(model, X_test, y_test, class_to_idx):
    y_pred = model.predict(X_test)
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    y_test_names = [idx_to_class[i] for i in y_test]
    y_pred_names = [idx_to_class[i] for i in y_pred]
    print("\nClassification Report:\n")
    print(classification_report(y_test_names, y_pred_names))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test_names, y_pred_names))

def main():
    # Assume we have processed feature files for each dataset; combine them.
    dataset_names = [name for name in os.listdir(DATA_ROOT) if name.endswith('_features.npy')]
    X_all = []
    y_all = []
    for feat_file in dataset_names:
        dataset_name = feat_file.replace('_features.npy', '')
        X, y = load_dataset(dataset_name)
        X_all.append(X)
        y_all.append(y)
    X_all = np.vstack(X_all)
    y_all = np.concatenate(y_all)
    y_enc, class_to_idx = encode_labels(y_all)
    X_train, X_test, y_train, y_test = train_test_split(X_all, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
    model = train_classifier(X_train, y_train, classifier='rf')
    evaluate(model, X_test, y_test, class_to_idx)
    # Save model and label mapping
    model_path = os.path.join(MODEL_DIR, "fatigue_classifier.pkl")
    joblib.dump({"model": model, "class_to_idx": class_to_idx}, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()

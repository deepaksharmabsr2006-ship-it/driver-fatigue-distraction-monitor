"""
Pure-NumPy Machine Learning Fallback (Random Forest, RBF SVM, Metrics & Splitting).

Used automatically only if Scikit-Learn / SciPy compiled DLLs are blocked by
Windows Application Control policies. Provides genuine fit, predict, predict_proba,
and held-out evaluation metrics using NumPy only.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


class NumpyStandardScaler:
    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "NumpyStandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std < 1e-8] = 1.0
        self.scale_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class _CARTNode:
    def __init__(
        self,
        feature: int = -1,
        threshold: float = 0.0,
        left: Optional["_CARTNode"] = None,
        right: Optional["_CARTNode"] = None,
        probs: Optional[np.ndarray] = None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.probs = probs


class _CARTTree:
    def __init__(self, max_depth: int = 10, min_samples_split: int = 2, max_features: int = 6, seed: int = 42) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = np.random.default_rng(seed)
        self.n_classes = 0
        self.root: Optional[_CARTNode] = None

    def fit(self, X: np.ndarray, y_idx: np.ndarray, n_classes: int) -> None:
        self.n_classes = n_classes
        self.root = self._grow(X, y_idx, depth=0)

    def _gini(self, y_idx: np.ndarray) -> float:
        if len(y_idx) == 0:
            return 0.0
        counts = np.bincount(y_idx, minlength=self.n_classes)
        p = counts / float(len(y_idx))
        return float(1.0 - np.sum(p * p))

    def _grow(self, X: np.ndarray, y_idx: np.ndarray, depth: int) -> _CARTNode:
        counts = np.bincount(y_idx, minlength=self.n_classes)
        probs = counts / max(1.0, float(len(y_idx)))

        if depth >= self.max_depth or len(y_idx) < self.min_samples_split or np.sum(counts > 0) <= 1:
            return _CARTNode(probs=probs)

        n_samples, n_feats = X.shape
        feat_subset = self.rng.choice(n_feats, size=min(self.max_features, n_feats), replace=False)

        best_gini = 1e9
        best_feat = -1
        best_thr = 0.0

        for f in feat_subset:
            col = X[:, f]
            vals = np.unique(col)
            if len(vals) <= 1:
                continue
            if len(vals) > 16:
                thresholds = np.quantile(col, np.linspace(0.1, 0.9, 9))
            else:
                thresholds = 0.5 * (vals[:-1] + vals[1:])

            for thr in thresholds:
                left_mask = col <= thr
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue
                g = (n_left * self._gini(y_idx[left_mask]) + n_right * self._gini(y_idx[~left_mask])) / n_samples
                if g < best_gini:
                    best_gini = g
                    best_feat = int(f)
                    best_thr = float(thr)

        if best_feat == -1:
            return _CARTNode(probs=probs)

        mask = X[:, best_feat] <= best_thr
        left = self._grow(X[mask], y_idx[mask], depth + 1)
        right = self._grow(X[~mask], y_idx[~mask], depth + 1)
        return _CARTNode(feature=best_feat, threshold=best_thr, left=left, right=right)

    def _predict_row(self, row: np.ndarray) -> np.ndarray:
        node = self.root
        while node is not None and node.probs is None:
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.probs if node is not None and node.probs is not None else np.ones(self.n_classes) / self.n_classes

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.vstack([self._predict_row(r) for r in X])


class NumpyRandomForestPipeline:
    """Pure-NumPy Random Forest Classifier with StandardScaler and predict_proba."""

    def __init__(self, n_estimators: int = 40, max_depth: int = 10, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.scaler = NumpyStandardScaler()
        self.classes_: np.ndarray = np.array([])
        self._trees: List[_CARTTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyRandomForestPipeline":
        X_s = self.scaler.fit_transform(np.asarray(X, dtype=np.float64))
        y_arr = np.asarray(y, dtype=str)
        self.classes_ = np.array(sorted(set(y_arr)))
        cls_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([cls_to_idx[c] for c in y_arr], dtype=int)

        n_samples, n_feats = X_s.shape
        max_feats = max(2, int(np.sqrt(n_feats)))
        rng = np.random.default_rng(self.random_state)
        self._trees = []

        for t in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree = _CARTTree(
                max_depth=self.max_depth,
                min_samples_split=2,
                max_features=max_feats,
                seed=self.random_state + t + 1,
            )
            tree.fit(X_s[boot_idx], y_idx[boot_idx], len(self.classes_))
            self._trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(np.asarray(X, dtype=np.float64))
        probs = np.mean([tree.predict_proba(X_s) for tree in self._trees], axis=0)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class NumpyRBFSVMPipeline:
    """
    Pure-NumPy RBF-Kernel Support Vector Machine (One-vs-Rest Dual Coordinate Descent).
    """

    def __init__(self, C: float = 2.0, gamma: Optional[float] = None, max_iter: int = 300) -> None:
        self.C = C
        self.gamma = gamma
        self.max_iter = max_iter
        self.scaler = NumpyStandardScaler()
        self.classes_: np.ndarray = np.array([])
        self._X_train: Optional[np.ndarray] = None
        self._alphas: List[np.ndarray] = []
        self._y_bins: List[np.ndarray] = []
        self._bs: List[float] = []
        self._gamma_val: float = 0.05

    def _rbf_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sq_a = np.sum(A * A, axis=1, keepdims=True)
        sq_b = np.sum(B * B, axis=1, keepdims=True).T
        dist_sq = np.maximum(0.0, sq_a + sq_b - 2.0 * (A @ B.T))
        return np.exp(-self._gamma_val * dist_sq)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyRBFSVMPipeline":
        X_s = self.scaler.fit_transform(np.asarray(X, dtype=np.float64))
        y_arr = np.asarray(y, dtype=str)
        self.classes_ = np.array(sorted(set(y_arr)))
        self._X_train = X_s
        self._gamma_val = self.gamma if self.gamma is not None else (1.0 / max(1, X_s.shape[1]))

        K = self._rbf_kernel(X_s, X_s)
        n = X_s.shape[0]

        self._alphas = []
        self._y_bins = []
        self._bs = []

        for cls in self.classes_:
            y_bin = np.where(y_arr == cls, 1.0, -1.0)
            alpha = np.zeros(n, dtype=np.float64)
            # Dual coordinate ascent on SVM hinge loss
            diag = np.diag(K) + 1e-6
            for _ in range(self.max_iter):
                for i in range(n):
                    margin = y_bin[i] * float(np.dot(alpha * y_bin, K[:, i]))
                    grad = 1.0 - margin
                    step = grad / diag[i]
                    alpha[i] = float(np.clip(alpha[i] + step, 0.0, self.C))

            # Estimate bias b from support vectors
            sv_mask = (alpha > 1e-5) & (alpha < self.C - 1e-5)
            if not np.any(sv_mask):
                sv_mask = alpha > 1e-5
            if np.any(sv_mask):
                preds_raw = (alpha * y_bin) @ K[:, sv_mask]
                b = float(np.mean(y_bin[sv_mask] - preds_raw))
            else:
                b = 0.0

            self._alphas.append(alpha)
            self._y_bins.append(y_bin)
            self._bs.append(b)

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(np.asarray(X, dtype=np.float64))
        K = self._rbf_kernel(X_s, self._X_train)
        scores = np.zeros((X_s.shape[0], len(self.classes_)), dtype=np.float64)
        for c_idx, (alpha, y_bin, b) in enumerate(zip(self._alphas, self._y_bins, self._bs)):
            scores[:, c_idx] = K @ (alpha * y_bin) + b
        return scores

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        return exp_s / np.sum(exp_s, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]


def train_test_split_np(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y, dtype=str)
    train_idx: List[int] = []
    test_idx: List[int] = []

    for cls in sorted(set(y_arr)):
        idx = np.where(y_arr == cls)[0].copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size))) if len(idx) > 1 else 0
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y_arr[train_idx], y_arr[test_idx]


def compute_metrics_np(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Tuple[float, float, float, float, List[List[int]], str]:
    y_t = np.asarray(y_true, dtype=str)
    y_p = np.asarray(y_pred, dtype=str)
    k = len(class_names)
    cls_to_i = {c: i for i, c in enumerate(class_names)}
    cm = np.zeros((k, k), dtype=int)
    for yt, yp in zip(y_t, y_p):
        if yt in cls_to_i and yp in cls_to_i:
            cm[cls_to_i[yt], cls_to_i[yp]] += 1

    acc = float(np.mean(y_t == y_p)) if len(y_t) else 0.0
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    lines = [f"{'Class':<15} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>9}"]

    for i, cname in enumerate(class_names):
        tp = float(cm[i, i])
        fp = float(np.sum(cm[:, i]) - tp)
        fn = float(np.sum(cm[i, :]) - tp)
        sup = int(np.sum(cm[i, :]))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        lines.append(f"{cname:<15} {p:>10.3f} {r:>10.3f} {f1:>10.3f} {sup:>9d}")

    p_mac = float(np.mean(precisions)) if precisions else 0.0
    r_mac = float(np.mean(recalls)) if recalls else 0.0
    f1_mac = float(np.mean(f1s)) if f1s else 0.0
    lines.append("-" * 58)
    lines.append(f"{'Macro Avg':<15} {p_mac:>10.3f} {r_mac:>10.3f} {f1_mac:>10.3f} {len(y_t):>9d}")
    return acc, p_mac, r_mac, f1_mac, cm.tolist(), "\n".join(lines)

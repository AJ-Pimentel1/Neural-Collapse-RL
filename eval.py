"""Neural collapse metrics (NC1-NC4), accuracy, norms, and metric standardization.

All quantities are computed on the training set from a single full pass over
the penultimate-layer features. Metrics are computed in float64 so the
pseudo-inverse in NC1 is stable once Sigma_B becomes (near) rank C - 1.
"""

import json
import math
from dataclasses import dataclass

import numpy as np
import tensorflow as tf


@dataclass
class ClassStatistics:
    """Feature statistics needed by the NC metrics."""
    global_mean: tf.Tensor  # (d,)
    class_means: tf.Tensor  # (C, d), uncentered
    M: tf.Tensor            # (d, C), class means centered by the global mean, columns mu_c
    sigma_w: tf.Tensor      # (d, d) within-class covariance
    sigma_b: tf.Tensor      # (d, d) between-class covariance


def collect_features(model, X):
    """Return (features H, logits) for every sample in X with training=False."""
    H = model.extract_features(X, training=False)
    return H, model.classifier(H)


def compute_class_statistics(H, y, num_classes) -> ClassStatistics:
    """Compute the global mean, class means, centered mean matrix M, Sigma_W, and Sigma_B."""
    H = tf.cast(H, tf.float64)
    global_mean = tf.reduce_mean(H, axis=0)
    class_means = tf.stack([tf.reduce_mean(tf.boolean_mask(H, y == c), axis=0)
                            for c in range(num_classes)])
    within = H - tf.gather(class_means, y)
    sigma_w = tf.matmul(within, within, transpose_a=True) / tf.cast(tf.shape(H)[0], tf.float64)
    M = tf.transpose(class_means - global_mean)
    sigma_b = tf.matmul(M, M, transpose_b=True) / num_classes
    return ClassStatistics(global_mean, class_means, M, sigma_w, sigma_b)


def compute_nc1(stats: ClassStatistics, num_classes) -> float:
    """Variability collapse: Tr(Sigma_W Sigma_B^dagger) / C."""
    return float(tf.linalg.trace(stats.sigma_w @ tf.linalg.pinv(stats.sigma_b))) / num_classes


def compute_nc2(stats: ClassStatistics, num_classes) -> float:
    """Convergence to simplex ETF.

    Frobenius distance between the normalized class-mean Gram matrix
    M^T M / ||M^T M||_F and the normalized simplex-ETF Gram matrix
    (C/(C-1)) (I - 11^T / C).
    """
    G = tf.matmul(stats.M, stats.M, transpose_a=True)
    C = num_classes
    etf = (C / (C - 1)) * (tf.eye(C, dtype=tf.float64) - tf.ones((C, C), dtype=tf.float64) / C)
    return float(tf.norm(G / tf.norm(G) - etf / tf.norm(etf)))


def compute_nc3(stats: ClassStatistics, classifier_weight) -> float:
    """Convergence to self-duality: || W^T/||W||_F - M/||M||_F ||_F, with W of shape (C, d)."""
    Wt = tf.transpose(tf.cast(classifier_weight, tf.float64))
    return float(tf.norm(Wt / tf.norm(Wt) - stats.M / tf.norm(stats.M)))


def compute_nc4(H, logits, stats: ClassStatistics) -> float:
    """Fraction of samples where the network's argmax disagrees with the nearest class mean."""
    H = tf.cast(H, tf.float64)
    sq_dists = tf.reduce_sum(tf.square(H[:, None, :] - stats.class_means[None, :, :]), axis=-1)
    ncc_preds = tf.argmin(sq_dists, axis=1)
    model_preds = tf.argmax(logits, axis=1)
    return float(tf.reduce_mean(tf.cast(model_preds != ncc_preds, tf.float64)))


def compute_loss_and_accuracy(logits, y) -> tuple[float, float]:
    """Return (mean cross-entropy loss, accuracy in [0, 1])."""
    loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True))
    acc = tf.reduce_mean(tf.cast(tf.argmax(logits, axis=1, output_type=tf.int32) == y, tf.float32))
    return float(loss), float(acc)


def compute_norms(H, classifier_weight) -> tuple[float, float]:
    """Return (mean feature norm ||h||, classifier Frobenius norm ||W||_F)."""
    return float(tf.reduce_mean(tf.norm(H, axis=1))), float(tf.norm(classifier_weight))


def evaluate_checkpoint(model, X, y, num_classes) -> dict:
    """Compute every training-set quantity for one checkpoint.

    Returns a dict of floats: loss, acc, nc1, nc2, nc3, nc4, feature_norm,
    weight_norm. If the loss is not finite (a diverged run) the NC metrics and
    norms are NaN instead of being computed.
    """
    H, logits = collect_features(model, X)
    loss, acc = compute_loss_and_accuracy(logits, y)
    out = {"loss": loss, "acc": acc}
    if not math.isfinite(loss):
        return out | {k: float("nan") for k in ("nc1", "nc2", "nc3", "nc4", "feature_norm", "weight_norm")}
    W = model.classifier_weight
    stats = compute_class_statistics(H, y, num_classes)
    feature_norm, weight_norm = compute_norms(H, W)
    return out | {
        "nc1": compute_nc1(stats, num_classes),
        "nc2": compute_nc2(stats, num_classes),
        "nc3": compute_nc3(stats, W),
        "nc4": compute_nc4(H, logits, stats),
        "feature_norm": feature_norm,
        "weight_norm": weight_norm,
    }


class NCStandardizer:
    """Standardizes the raw NC metrics (so no single metric dominates D) and accuracy.

    NC~_i = clip((NC_i - m_i) / s_i, -3, 3) and D = mean_i NC~_i (lower = more
    collapsed). m_i is the median and s_i = IQR_i / 1.349 (equal to the standard
    deviation for normal data) over all checkpoints of a reference pool of runs
    (SGD baseline plus runs with uniformly random actions). Median and IQR are
    used instead of mean and s.d. because high learning rates produce transient
    NC1 spikes in the thousands. The statistics are fit once and then frozen, so
    the reward stays stationary during agent training.
    """

    METRICS = ("nc1", "nc2", "nc3", "nc4")
    # Training accuracy is standardized with the same rule so the reward's accuracy and
    # collapse terms are in the same units (one robust s.d. of the reference pool).
    ACC = "acc"
    CLIP = 3.0

    def __init__(self, center=None, scale=None, n_records=0):
        self.center = center or {}
        self.scale = scale or {}
        self.n_records = n_records

    def fit(self, records: list[dict]) -> "NCStandardizer":
        """Fit median and IQR-based scale per NC metric and for accuracy.

        Checkpoints whose loss is not finite (diverged runs) are skipped: their NC
        metrics are NaN and their accuracy (argmax of NaN logits) is meaningless.
        """
        finite = [r for r in records if math.isfinite(r["loss"])]
        for k in self.METRICS + (self.ACC,):
            vals = np.array([r[k] for r in finite], dtype=float)
            vals = vals[np.isfinite(vals)]
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            self.center[k] = float(q50)
            self.scale[k] = float(max((q75 - q25) / 1.349, 1e-12))
        self.n_records = len(records)
        return self

    def _z(self, k, value) -> float:
        return float(np.clip((value - self.center[k]) / self.scale[k], -self.CLIP, self.CLIP))

    def transform(self, metrics: dict) -> dict:
        """Return clip((NC_i - m_i) / s_i, -3, 3) for each NC metric (NaN stays NaN)."""
        return {k: self._z(k, metrics[k]) for k in self.METRICS}

    def standardize_acc(self, acc: float) -> float:
        """Return clip((Acc - m_acc) / s_acc, -3, 3)."""
        return self._z(self.ACC, acc)

    def composite_distance(self, metrics: dict) -> float:
        """Return D: the equal-weight average of the four standardized metrics."""
        return float(np.mean(list(self.transform(metrics).values())))

    def save(self, path: str) -> None:
        """Write the frozen statistics to JSON."""
        with open(path, "w") as f:
            json.dump({"center": self.center, "scale": self.scale, "n_records": self.n_records,
                       "clip": self.CLIP, "scale_rule": "IQR / 1.349"}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "NCStandardizer":
        """Load frozen statistics written by save."""
        with open(path) as f:
            d = json.load(f)
        if cls.ACC not in d["center"]:
            raise ValueError(f"{path} has no accuracy statistics; refit with "
                             "`python train_agents.py fit-standardizer`")
        return cls(d["center"], d["scale"], d["n_records"])

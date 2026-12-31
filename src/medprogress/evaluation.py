"""Leakage-aware model training, evaluation and missing-modality stress tests."""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import (
    CLINICAL_COLS,
    FEATURE_COLS,
    IMAGE_COLS,
    MODALITY_FEATURES,
    MISSING_COLS,
    STAGE_LABELS,
    TARGET_COL,
    WEARABLE_COLS,
)


@dataclass
class Preprocessor:
    """Simple median imputation and standardization fitted on training data only."""
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Preprocessor":
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("Training features must be a non-empty 2-D array")
        median = np.zeros(x.shape[1], dtype=np.float64)
        for j in range(x.shape[1]):
            finite = x[np.isfinite(x[:, j]), j]
            median[j] = float(np.median(finite)) if finite.size else 0.0
        filled = np.where(np.isfinite(x), x, median)
        mean = filled.mean(axis=0)
        scale = filled.std(axis=0)
        scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
        return cls(median=median, mean=mean, scale=scale)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.median.shape[0]:
            raise ValueError("Feature dimensions do not match fitted preprocessor")
        filled = np.where(np.isfinite(x), x, self.median)
        return np.clip((filled - self.mean) / self.scale, -10.0, 10.0).astype(np.float32)


def classification_metrics(y_true, y_pred) -> dict[str, Any]:
    return {
        "n_test_examples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=STAGE_LABELS, average="macro", zero_division=0)),
        "per_class": classification_report(
            y_true, y_pred, labels=STAGE_LABELS, output_dict=True, zero_division=0
        ),
    }


def compute_transition_metrics(
    y_true: np.ndarray,
    current_stage: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int]:
    """Evaluate whether a model detects stage transitions rather than only repeating current_stage."""
    y_true_arr = np.asarray(y_true, dtype=int)
    current_arr = np.asarray(current_stage, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    actual_change = y_true_arr != current_arr
    predicted_change = y_pred_arr != current_arr
    n_actual_changes = int(actual_change.sum())
    true_positive = int((actual_change & predicted_change).sum())
    false_positive = int((~actual_change & predicted_change).sum())
    false_negative = int((actual_change & ~predicted_change).sum())

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )
    change_f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    exact_changed_accuracy = (
        float((y_pred_arr[actual_change] == y_true_arr[actual_change]).mean())
        if n_actual_changes else float("nan")
    )
    return {
        "actual_change_windows": n_actual_changes,
        "exact_changed_accuracy": exact_changed_accuracy,
        "change_precision": float(precision),
        "change_recall": float(recall),
        "change_f1": float(change_f1),
    }


def build_classical_model(kind: str, seed: int = 42) -> Pipeline:
    if kind == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=180,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", estimator),
        ])
    if kind == "logistic_regression":
        estimator = LogisticRegression(max_iter=1200, class_weight="balanced", random_state=seed)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])
    if kind == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=seed,
        )
        return Pipeline([("model", estimator)])
    raise ValueError("kind must be 'random_forest', 'logistic_regression', or 'hist_gradient_boosting'")


def benchmark_modalities(
    train: pd.DataFrame,
    test: pd.DataFrame,
    kind: str = "random_forest",
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit comparable classical models on each feature group and fused inputs."""
    rows: list[dict] = []
    predictions: dict[str, np.ndarray] = {}
    y_train = train[TARGET_COL].astype(int).to_numpy()
    y_test = test[TARGET_COL].astype(int).to_numpy()
    for group, columns in MODALITY_FEATURES.items():
        model = build_classical_model(kind, seed=seed)
        model.fit(train[columns].astype(float), y_train)
        pred = model.predict(test[columns].astype(float)).astype(int)
        metrics = classification_metrics(y_test, pred)
        rows.append({
            "model": kind.replace("_", " ").title(),
            "feature_group": group,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "n_test_examples": metrics["n_test_examples"],
        })
        predictions[group] = pred
    # Persistence and majority baselines are always reported
    persistence_pred = test["current_stage"].astype(int).to_numpy()
    persistence = classification_metrics(y_test, persistence_pred)
    rows.append({
        "model": "Persistence baseline",
        "feature_group": "Current stage only",
        "accuracy": persistence["accuracy"],
        "macro_f1": persistence["macro_f1"],
        "n_test_examples": persistence["n_test_examples"],
    })
    predictions["Current stage only"] = persistence_pred
    majority_stage = int(pd.Series(y_train).mode().iloc[0])
    majority_pred = np.full(len(y_test), majority_stage, dtype=int)
    majority = classification_metrics(y_test, majority_pred)
    rows.append({
        "model": f"Majority baseline (stage {majority_stage})",
        "feature_group": "Training majority class",
        "accuracy": majority["accuracy"],
        "macro_f1": majority["macro_f1"],
        "n_test_examples": majority["n_test_examples"],
    })
    predictions["Training majority class"] = majority_pred
    return pd.DataFrame(rows), predictions


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class MultimodalFusionNet(nn.Module):
    """Gated multimodal visit encoder with residual blocks and LayerNorm (safe for any batch size)."""
    def __init__(self, n_stages: int = 4):
        super().__init__()
        self.n_image = len(IMAGE_COLS)
        self.n_wearable = len(WEARABLE_COLS)
        self.n_clinical = len(CLINICAL_COLS) + len(MISSING_COLS)
        self.image_encoder = nn.Sequential(
            nn.Linear(self.n_image, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.ReLU(),
        )
        self.wearable_encoder = nn.Sequential(
            nn.Linear(self.n_wearable, 48), nn.LayerNorm(48), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(48, 32), nn.LayerNorm(32), nn.ReLU(),
        )
        self.clinical_encoder = nn.Sequential(
            nn.Linear(self.n_clinical, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(96, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.20),
            _ResidualBlock(64, dropout=0.15),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.ReLU(),
        )
        self.classifier = nn.Linear(32, n_stages)
        self.current_stage_skip = nn.Linear(1, n_stages)

    def encode_visits(
        self,
        x: torch.Tensor,
        image_present: torch.Tensor | None = None,
        wearable_present: torch.Tensor | None = None,
    ) -> torch.Tensor:
        image = self.image_encoder(x[:, : self.n_image])
        wearable = self.wearable_encoder(x[:, self.n_image : self.n_image + self.n_wearable])
        clinical = self.clinical_encoder(
            x[:, self.n_image + self.n_wearable : self.n_image + self.n_wearable + self.n_clinical]
        )
        if image_present is not None:
            image = image * image_present.unsqueeze(1)
        if wearable_present is not None:
            wearable = wearable * wearable_present.unsqueeze(1)
        return self.fusion(torch.cat([image, wearable, clinical], dim=1))

    def forward(
        self,
        x: torch.Tensor,
        image_present: torch.Tensor | None = None,
        wearable_present: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fused = self.encode_visits(x, image_present=image_present, wearable_present=wearable_present)
        logits = self.classifier(fused)
        current_stage_index = FEATURE_COLS.index("current_stage_scaled")
        return logits + self.current_stage_skip(x[:, current_stage_index : current_stage_index + 1])


class LongitudinalFusionNet(nn.Module):
    """Sequence-aware multimodal fusion model using a GRU over causal visit histories."""
    def __init__(self, n_stages: int = 4):
        super().__init__()
        self.visit_encoder = MultimodalFusionNet(n_stages=n_stages)
        self.gru = nn.GRU(input_size=32, hidden_size=32, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, n_stages),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        img_seq: torch.Tensor,
        wear_seq: torch.Tensor,
        seq_lengths: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, n_features = x_seq.shape
        flat_x = x_seq.reshape(batch_size * seq_len, n_features)
        flat_img = img_seq.reshape(batch_size * seq_len)
        flat_wear = wear_seq.reshape(batch_size * seq_len)
        visit_embs = self.visit_encoder.encode_visits(
            flat_x, image_present=flat_img, wearable_present=flat_wear
        ).reshape(batch_size, seq_len, 32)

        packed = nn.utils.rnn.pack_padded_sequence(
            visit_embs,
            seq_lengths.detach().cpu().clamp(min=1),
            batch_first=True,
            enforce_sorted=False,
        )
        _, h_n = self.gru(packed)
        seq_summary = h_n[-1]
        last_indices = (seq_lengths - 1).clamp(min=0)
        current_visit_emb = visit_embs[torch.arange(batch_size, device=x_seq.device), last_indices]
        current_x = x_seq[torch.arange(batch_size, device=x_seq.device), last_indices]
        current_stage_index = FEATURE_COLS.index("current_stage_scaled")
        skip = self.visit_encoder.current_stage_skip(
            current_x[:, current_stage_index : current_stage_index + 1]
        )
        return self.head(torch.cat([seq_summary, current_visit_emb], dim=1)) + skip


def _modality_presence_masks(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    img_present = 1.0 - frame["image_missing"].to_numpy(dtype=np.float32)
    wear_present = 1.0 - frame["wearable_missing"].to_numpy(dtype=np.float32)
    return (
        np.array(np.clip(img_present, 0.0, 1.0), dtype=np.float32, copy=True),
        np.array(np.clip(wear_present, 0.0, 1.0), dtype=np.float32, copy=True),
    )


def build_patient_sequences(
    frame: pd.DataFrame,
    x_scaled: np.ndarray,
    img_present: np.ndarray,
    wear_present: np.ndarray,
    max_seq_len: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build causal right-padded visit sequences for each row in frame."""
    n_rows, n_features = x_scaled.shape
    x_seq = np.zeros((n_rows, max_seq_len, n_features), dtype=np.float32)
    img_seq = np.zeros((n_rows, max_seq_len), dtype=np.float32)
    wear_seq = np.zeros((n_rows, max_seq_len), dtype=np.float32)
    seq_lengths = np.ones(n_rows, dtype=np.int64)

    patient_ids = frame["patient_id"].to_numpy()
    times = frame["time_months"].to_numpy(dtype=float)
    grouped: dict[Any, list[int]] = {}
    for idx, pid in enumerate(patient_ids):
        grouped.setdefault(pid, []).append(idx)
    for indices in grouped.values():
        indices.sort(key=lambda pos: times[pos])
        for pos_in_patient, row_idx in enumerate(indices):
            start = max(0, pos_in_patient - max_seq_len + 1)
            prefix = indices[start : pos_in_patient + 1]
            length = len(prefix)
            x_seq[row_idx, :length] = x_scaled[prefix]
            img_seq[row_idx, :length] = img_present[prefix]
            wear_seq[row_idx, :length] = wear_present[prefix]
            seq_lengths[row_idx] = length

    return x_seq, img_seq, wear_seq, seq_lengths


def _fit_neural_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    epochs: int,
    seed: int,
) -> tuple[LongitudinalFusionNet, Preprocessor, pd.DataFrame]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    preprocessor = Preprocessor.fit(train[FEATURE_COLS].to_numpy(dtype=float))
    x_train = np.array(
        preprocessor.transform(train[FEATURE_COLS].to_numpy(dtype=float)),
        dtype=np.float32,
        copy=True,
    )
    x_val = np.array(
        preprocessor.transform(validation[FEATURE_COLS].to_numpy(dtype=float)),
        dtype=np.float32,
        copy=True,
    )
    y_train = np.array(train[TARGET_COL].to_numpy(dtype=np.int64), dtype=np.int64, copy=True)
    y_val = np.array(validation[TARGET_COL].to_numpy(dtype=np.int64), dtype=np.int64, copy=True)

    img_train, wear_train = _modality_presence_masks(train)
    img_val, wear_val = _modality_presence_masks(validation)
    x_train_seq, img_train_seq, wear_train_seq, len_train = build_patient_sequences(
        train, x_train, img_train, wear_train
    )
    x_val_seq, img_val_seq, wear_val_seq, len_val = build_patient_sequences(
        validation, x_val, img_val, wear_val
    )

    model = LongitudinalFusionNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    class_counts = np.bincount(y_train, minlength=4).astype(np.float64)
    class_weights = np.where(
        class_counts > 0,
        np.clip(len(y_train) / (4.0 * np.maximum(class_counts, 1.0)), 0.5, 4.0),
        0.0,
    )
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
    stage_values = torch.arange(len(STAGE_LABELS), dtype=torch.float32)
    batch_size = min(64, max(8, len(x_train) // 4))
    train_ds = TensorDataset(
        torch.from_numpy(x_train_seq),
        torch.from_numpy(img_train_seq),
        torch.from_numpy(wear_train_seq),
        torch.from_numpy(len_train),
        torch.from_numpy(y_train),
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict] = []
    patience = 8
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        epoch_losses: list[float] = []
        for xb, img_b, wear_b, len_b, yb in loader:
            logits = model(xb, img_b, wear_b, len_b)
            ce_loss = F.cross_entropy(logits, yb, weight=weight_tensor)
            probs = F.softmax(logits, dim=1)
            expected_stage = (probs * stage_values).sum(dim=1)
            ordinal_loss = F.smooth_l1_loss(expected_stage, yb.float())
            loss = ce_loss + 0.35 * ordinal_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().item()))

        model.eval()
        with torch.no_grad():
            val_logits = model(
                torch.from_numpy(x_val_seq),
                torch.from_numpy(img_val_seq),
                torch.from_numpy(wear_val_seq),
                torch.from_numpy(len_val),
            )
            val_pred = val_logits.argmax(dim=1).cpu().numpy()
        val_metrics = classification_metrics(y_val, val_pred)
        history.append({
            "epoch": epoch + 1,
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else float("nan"),
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
        })
        if val_metrics["macro_f1"] > best_f1 + 1e-6:
            best_f1 = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if epochs_without_improvement >= patience:
            break

    model.load_state_dict(best_state)
    return model, preprocessor, pd.DataFrame(history)


def _predict_neural_model(
    model: LongitudinalFusionNet,
    preprocessor: Preprocessor,
    frame: pd.DataFrame,
) -> np.ndarray:
    x = np.array(
        preprocessor.transform(frame[FEATURE_COLS].to_numpy(dtype=float)),
        dtype=np.float32,
        copy=True,
    )
    img_present, wear_present = _modality_presence_masks(frame)
    x_seq, img_seq, wear_seq, seq_len = build_patient_sequences(frame, x, img_present, wear_present)
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(x_seq),
            torch.from_numpy(img_seq),
            torch.from_numpy(wear_seq),
            torch.from_numpy(seq_len),
        )
        return logits.argmax(dim=1).cpu().numpy().astype(int)


def train_neural_fusion(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    epochs: int = 20,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray, pd.DataFrame]:
    """Train longitudinal fusion model; fit preprocessing on train only; select by validation macro-F1."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    model, preprocessor, history = _fit_neural_model(train, validation, epochs, seed)
    predictions = _predict_neural_model(model, preprocessor, test)
    y_test = np.array(test[TARGET_COL].to_numpy(dtype=np.int64), dtype=np.int64, copy=True)
    metrics = classification_metrics(y_test, predictions)
    return metrics, predictions, history


def mask_test_modalities(
    test: pd.DataFrame,
    probability: float,
    seed: int = 42,
    mechanism: str = "mcar",
) -> pd.DataFrame:
    """Apply test-time modality dropout without mutating the input frame.

    Supports 'mcar' (uniform random) and 'severity_mar' (higher dropout for higher stages).
    """
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability must be between 0 and 1")
    if mechanism not in ("mcar", "severity_mar"):
        raise ValueError("mechanism must be 'mcar' or 'severity_mar'")
    rng = np.random.default_rng(seed)
    masked = test.copy(deep=True)
    if mechanism == "mcar":
        row_probs = np.full(len(masked), probability, dtype=float)
    else:
        severity = masked["current_stage"].to_numpy(dtype=float) / 3.0
        row_probs = np.clip(probability * (0.5 + 0.75 * severity), 0.0, 1.0)
    image_mask = rng.random(len(masked)) < row_probs
    wearable_mask = rng.random(len(masked)) < row_probs
    if image_mask.any():
        masked.loc[image_mask, IMAGE_COLS] = np.nan
        masked.loc[image_mask, "image_missing"] = 1
    if wearable_mask.any():
        masked.loc[wearable_mask, WEARABLE_COLS] = np.nan
        masked.loc[wearable_mask, "wearable_missing"] = 1
    return masked


def evaluate_missingness_stress(
    train: pd.DataFrame,
    test: pd.DataFrame,
    probabilities: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50),
    seed: int = 42,
    model_kind: str = "random_forest",
    mechanisms: tuple[str, ...] = ("mcar", "severity_mar"),
) -> pd.DataFrame:
    """Evaluate a fixed classical model under added inference-time MCAR and MAR modality dropout."""
    model = build_classical_model(model_kind, seed=seed)
    model.fit(train[FEATURE_COLS].astype(float), train[TARGET_COL].astype(int))
    rows: list[dict] = []
    y_test = test[TARGET_COL].astype(int).to_numpy()
    for mechanism in mechanisms:
        for probability in probabilities:
            masked = mask_test_modalities(
                test, probability, seed=seed + int(probability * 1000), mechanism=mechanism
            )
            pred = model.predict(masked[FEATURE_COLS].astype(float))
            metrics = classification_metrics(y_test, pred)
            rows.append({
                "model": model_kind.replace("_", " ").title(),
                "mechanism": mechanism,
                "additional_test_time_modality_dropout": probability,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "n_test_examples": metrics["n_test_examples"],
            })
    return pd.DataFrame(rows)


def evaluate_neural_missingness_stress(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    probabilities: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50),
    epochs: int = 20,
    seed: int = 42,
    mechanisms: tuple[str, ...] = ("mcar", "severity_mar"),
) -> pd.DataFrame:
    """Evaluate the longitudinal neural fusion model under added inference-time MCAR and MAR dropout."""
    model, preprocessor, _ = _fit_neural_model(train, validation, epochs, seed)
    rows: list[dict] = []
    y_test = test[TARGET_COL].astype(int).to_numpy()
    for mechanism in mechanisms:
        for probability in probabilities:
            masked = mask_test_modalities(
                test, probability, seed=seed + int(probability * 1000), mechanism=mechanism
            )
            pred = _predict_neural_model(model, preprocessor, masked)
            metrics = classification_metrics(y_test, pred)
            rows.append({
                "model": "Neural multimodal fusion",
                "mechanism": mechanism,
                "additional_test_time_modality_dropout": probability,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "n_test_examples": metrics["n_test_examples"],
            })
    return pd.DataFrame(rows)


def subgroup_metrics(test: pd.DataFrame, predictions: np.ndarray, train: pd.DataFrame) -> pd.DataFrame:
    """Report descriptive test metrics by available age/sex codes, if provided."""
    if len(predictions) != len(test):
        raise ValueError("Prediction count must match test rows")

    age_train = pd.to_numeric(train["age_scaled"], errors="coerce")
    age_test = pd.to_numeric(test["age_scaled"], errors="coerce")
    sex_test = pd.to_numeric(test["sex_binary"], errors="coerce")
    if age_train.notna().any() and age_test.notna().any():
        threshold = float(age_train.median())
        age_label = f"Age <= training median ({threshold * 100:.1f} years)"
        age_label_high = f"Age > training median ({threshold * 100:.1f} years)"
        age_low_mask = (age_test <= threshold).fillna(False).to_numpy(dtype=bool)
        age_high_mask = (age_test > threshold).fillna(False).to_numpy(dtype=bool)
    elif age_train.notna().any():
        age_label = "Age <= training median (test age unavailable)"
        age_label_high = "Age > training median (test age unavailable)"
        age_low_mask = np.zeros(len(test), dtype=bool)
        age_high_mask = np.zeros(len(test), dtype=bool)
    else:
        age_label = "Age <= training median (unavailable)"
        age_label_high = "Age > training median (unavailable)"
        age_low_mask = np.zeros(len(test), dtype=bool)
        age_high_mask = np.zeros(len(test), dtype=bool)

    groups = {
        "Sex/code group 0": sex_test.eq(0).fillna(False).to_numpy(dtype=bool),
        "Sex/code group 1": sex_test.eq(1).fillna(False).to_numpy(dtype=bool),
        age_label: age_low_mask,
        age_label_high: age_high_mask,
    }
    y_true = test[TARGET_COL].astype(int).to_numpy()
    rows = []
    for name, mask in groups.items():
        n = int(mask.sum())
        if n == 0:
            rows.append({
                "subgroup": name,
                "n": 0,
                "accuracy": np.nan,
                "macro_f1": np.nan,
                "caution": "No available test examples for this group",
            })
            continue
        metrics = classification_metrics(y_true[mask], np.asarray(predictions)[mask])
        rows.append({
            "subgroup": name,
            "n": n,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "caution": "Small subgroup; descriptive only" if n < 30 else "Descriptive only; not evidence of fairness",
        })
    return pd.DataFrame(rows)


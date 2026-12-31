"""Orchestration for the reproducible end-to-end demonstration."""
from __future__ import annotations

from typing import Any
import platform

import numpy as np
import pandas as pd
import sklearn
import torch

from .causal import simulate_treatment_effect
from .data import TARGET_COL, create_forecast_examples, make_synthetic_cohort, split_by_patient
from .evaluation import (
    benchmark_modalities,
    classification_metrics,
    evaluate_missingness_stress,
    evaluate_neural_missingness_stress,
    subgroup_metrics,
    train_neural_fusion,
)


def run_experiment(
    n_patients: int = 400,
    seed: int = 42,
    epochs: int = 20,
    cohort: pd.DataFrame | None = None,
    scenario: str = "progression_signal",
    simple_numbers: bool = False,
) -> dict[str, Any]:
    """Run the progression workflow on generated or validated visit-level data.

    The separate causal-effect example always uses a new synthetic dataset; it is
    not estimated from a user-supplied progression cohort.
    """
    is_synthetic = cohort is None
    if cohort is None:
        cohort = make_synthetic_cohort(n_patients=n_patients, seed=seed, scenario=scenario)
    else:
        cohort = cohort.copy(deep=True)
    examples = create_forecast_examples(cohort)
    splits = split_by_patient(examples, seed=seed)

    training_classes = set(splits.train[TARGET_COL].astype(int).unique())
    if len(training_classes) < 2:
        class_description = (
            ", ".join(str(value) for value in sorted(training_classes))
            if training_classes else "none"
        )
        raise ValueError(
            "The training partition contains only one next-visit stage class "
            f"({class_description}). The classifiers need at least two target classes. "
            "Use more participants and follow-up records with different next-visit stages, "
            "and verify the stage-label mapping before rerunning."
        )

    y_test = splits.test[TARGET_COL].astype(int).to_numpy()

    if simple_numbers:
        # The simple-number sheet contains only stage labels.  Running the full
        # multimodal pipeline on all-NaN feature columns produces meaningless
        # metrics, so only the two stage-only baselines are reported.
        persistence_pred = splits.test["current_stage"].astype(int).to_numpy()
        majority_stage = int(pd.Series(splits.train[TARGET_COL].astype(int)).mode().iloc[0])
        majority_pred = np.full(len(y_test), majority_stage, dtype=int)
        persistence_metrics = classification_metrics(y_test, persistence_pred)
        majority_metrics = classification_metrics(y_test, majority_pred)
        benchmarks = pd.DataFrame([
            {
                "model": "Persistence baseline",
                "feature_group": "Current stage only",
                "accuracy": persistence_metrics["accuracy"],
                "macro_f1": persistence_metrics["macro_f1"],
                "n_test_examples": persistence_metrics["n_test_examples"],
            },
            {
                "model": f"Majority baseline (stage {majority_stage})",
                "feature_group": "Training majority class",
                "accuracy": majority_metrics["accuracy"],
                "macro_f1": majority_metrics["macro_f1"],
                "n_test_examples": majority_metrics["n_test_examples"],
            },
        ])
        rf_predictions = {"Multimodal fusion": persistence_pred}
        lr_predictions = {"Multimodal fusion": persistence_pred}
        hgb_predictions = {"Multimodal fusion": persistence_pred}
        neural_predictions = persistence_pred
        neural_metrics = {
            "n_test_examples": int(len(y_test)),
            "accuracy": float("nan"),
            "macro_f1": float("nan"),
            "per_class": {},
        }
        history = pd.DataFrame()
        missingness = pd.DataFrame()
        fairness = pd.DataFrame()
        causal = None
    else:
        rf_metrics, rf_predictions = benchmark_modalities(
            splits.train, splits.test, kind="random_forest", seed=seed
        )
        lr_metrics, lr_predictions = benchmark_modalities(
            splits.train, splits.test, kind="logistic_regression", seed=seed
        )
        hgb_metrics, hgb_predictions = benchmark_modalities(
            splits.train, splits.test, kind="hist_gradient_boosting", seed=seed
        )
        benchmarks = pd.concat([rf_metrics, lr_metrics, hgb_metrics], ignore_index=True)

        neural_metrics, neural_predictions, history = train_neural_fusion(
            splits.train, splits.validation, splits.test, epochs=epochs, seed=seed
        )
        neural_row = pd.DataFrame([{
            "model": "Neural multimodal fusion",
            "feature_group": "Multimodal fusion",
            "accuracy": neural_metrics["accuracy"],
            "macro_f1": neural_metrics["macro_f1"],
            "n_test_examples": neural_metrics["n_test_examples"],
        }])
        benchmarks = pd.concat([benchmarks, neural_row], ignore_index=True)

        missingness = pd.concat(
            [
                evaluate_missingness_stress(splits.train, splits.test, seed=seed, model_kind="random_forest"),
                evaluate_missingness_stress(splits.train, splits.test, seed=seed, model_kind="logistic_regression"),
                evaluate_missingness_stress(splits.train, splits.test, seed=seed, model_kind="hist_gradient_boosting"),
                evaluate_neural_missingness_stress(
                    splits.train, splits.validation, splits.test, epochs=epochs, seed=seed
                ),
            ],
            ignore_index=True,
        )
        fairness = subgroup_metrics(splits.test, neural_predictions, splits.train)
        _, causal = simulate_treatment_effect(seed=seed)
    return {
        "data_mode": (
            "simple_numbers"
            if simple_numbers
            else ("synthetic" if is_synthetic else "uploaded_csv")
        ),
        "synthetic_scenario": scenario if is_synthetic else None,
        "cohort": cohort,
        "examples": examples,
        "splits": splits,
        "benchmarks": benchmarks.sort_values(["model", "feature_group"]).reset_index(drop=True),
        "random_forest_predictions": rf_predictions["Multimodal fusion"],
        "logistic_regression_predictions": lr_predictions["Multimodal fusion"],
        "hist_gradient_boosting_predictions": hgb_predictions["Multimodal fusion"],
        "neural_predictions": neural_predictions,
        "neural_metrics": neural_metrics,
        "training_history": history,
        "missingness": missingness,
        "fairness": fairness,
        "causal": causal,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "torch": torch.__version__,
        },
    }

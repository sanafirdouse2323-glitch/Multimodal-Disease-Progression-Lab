import numpy as np
import torch

from medprogress.data import FEATURE_COLS, IMAGE_COLS, TARGET_COL, create_forecast_examples, make_synthetic_cohort, split_by_patient
from medprogress.evaluation import (
    LongitudinalFusionNet,
    MultimodalFusionNet,
    Preprocessor,
    benchmark_modalities,
    compute_transition_metrics,
    evaluate_missingness_stress,
    evaluate_neural_missingness_stress,
    mask_test_modalities,
    subgroup_metrics,
    train_neural_fusion,
)


def _splits(n=80, seed=3):
    examples = create_forecast_examples(make_synthetic_cohort(n, seed=seed))
    return split_by_patient(examples, seed=seed)


def test_preprocessor_is_fitted_from_training_values_only():
    train = np.array([[1.0, np.nan], [3.0, 4.0]])
    processor = Preprocessor.fit(train)
    assert processor.median.tolist() == [2.0, 4.0]
    transformed = processor.transform(np.array([[100.0, np.nan]]))
    assert transformed.shape == (1, 2)
    assert np.isfinite(transformed).all()
    assert processor.median.tolist() == [2.0, 4.0]


def test_neural_fusion_forward_has_four_stage_logits_and_gates_missing_modalities():
    model = MultimodalFusionNet()
    model.eval()
    x1 = torch.zeros(2, len(FEATURE_COLS))
    x2 = x1.clone()
    x2[:, :8] = 5.0
    output = model(x1)
    assert tuple(output.shape) == (2, 4)

    img_absent = torch.zeros(2)
    wear_present = torch.ones(2)
    out1 = model(x1, image_present=img_absent, wearable_present=wear_present)
    out2 = model(x2, image_present=img_absent, wearable_present=wear_present)
    assert torch.allclose(out1, out2)

    seq_model = LongitudinalFusionNet()
    seq_model.eval()
    seq_logits = seq_model(torch.zeros(3, 4, len(FEATURE_COLS)), torch.ones(3, 4), torch.ones(3, 4), torch.tensor([1, 2, 4]))
    assert tuple(seq_logits.shape) == (3, 4)


def test_modality_masking_is_validated_and_does_not_mutate_original():
    splits = _splits(60, 5)
    original = splits.test.copy(deep=True)
    masked = mask_test_modalities(splits.test, probability=1.0, seed=42)
    assert masked["image_missing"].eq(1).all()
    assert masked["wearable_missing"].eq(1).all()
    assert masked[IMAGE_COLS].isna().all().all()
    assert splits.test.equals(original)
    try:
        mask_test_modalities(splits.test, probability=1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid probability was not rejected")


def test_classical_benchmarks_and_neural_training_run_end_to_end():
    splits = _splits(90, 6)
    metrics, predictions = benchmark_modalities(splits.train, splits.test, "random_forest", seed=6)
    assert {"Imaging", "Wearables", "Clinical + temporal/current stage", "Multimodal fusion"}.issubset(
        set(metrics.feature_group)
    )
    assert np.isfinite(metrics[["accuracy", "macro_f1"]].to_numpy()).all()
    assert len(predictions["Multimodal fusion"]) == len(splits.test)
    neural_metrics, neural_pred, history = train_neural_fusion(
        splits.train, splits.validation, splits.test, epochs=2, seed=6
    )
    assert len(neural_pred) == len(splits.test)
    assert 0 <= neural_metrics["accuracy"] <= 1
    assert 0 <= neural_metrics["macro_f1"] <= 1
    assert len(history) == 2
    subgroup = subgroup_metrics(splits.test, neural_pred, splits.train)
    assert len(subgroup) == 4


def test_missingness_stress_runs_without_mutating_inputs():
    splits = _splits(90, 6)
    original = splits.test.copy(deep=True)
    stress = evaluate_missingness_stress(
        splits.train, splits.test, probabilities=(0.0, 0.25, 0.5), seed=6
    )
    assert list(stress.columns) == [
        "model",
        "mechanism",
        "additional_test_time_modality_dropout",
        "accuracy",
        "macro_f1",
        "n_test_examples",
    ]
    assert set(stress["mechanism"]) == {"mcar", "severity_mar"}
    assert len(stress) == 6
    assert np.isfinite(stress[["accuracy", "macro_f1"]].to_numpy()).all()
    assert splits.test.equals(original)

    nn_stress = evaluate_neural_missingness_stress(
        splits.train, splits.validation, splits.test, probabilities=(0.0, 0.5), epochs=2, seed=6
    )
    assert set(nn_stress["mechanism"]) == {"mcar", "severity_mar"}
    assert len(nn_stress) == 4

    hgb_metrics, hgb_pred = benchmark_modalities(
        splits.train, splits.test, "hist_gradient_boosting", seed=6
    )
    assert len(hgb_pred["Multimodal fusion"]) == len(splits.test)
    assert np.isfinite(hgb_metrics[["accuracy", "macro_f1"]].to_numpy()).all()

    t_metrics = compute_transition_metrics(
        np.array([0, 1, 2, 2]),
        np.array([0, 0, 2, 1]),
        np.array([0, 1, 2, 1]),
    )
    assert t_metrics["actual_change_windows"] == 2
    assert t_metrics["change_precision"] == 1.0
    assert t_metrics["change_recall"] == 0.5


def test_subgroup_metrics_handles_missing_test_age():
    splits = _splits(90, 6)
    neural_pred = np.full(len(splits.test), int(splits.test[TARGET_COL].mode().iloc[0]))
    test_without_age = splits.test.copy(deep=True)
    test_without_age["age_scaled"] = np.nan
    subgroup = subgroup_metrics(test_without_age, neural_pred, splits.train)
    age_rows = subgroup[subgroup["subgroup"].str.contains("test age unavailable")]
    assert len(age_rows) == 2
    assert (age_rows["n"] == 0).all()

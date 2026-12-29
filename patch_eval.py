from pathlib import Path

p = Path("src/medprogress/evaluation.py")
s = p.read_text()
old = '''def evaluate_missingness_stress(
    train: pd.DataFrame,
    test: pd.DataFrame,
    probabilities: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50),
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate fixed fused random forest under added inference-time modality dropout."""
    model = build_classical_model("random_forest", seed=seed)
    model.fit(train[FEATURE_COLS].astype(float), train[TARGET_COL].astype(int))
    rows: list[dict] = []
    y_test = test[TARGET_COL].astype(int).to_numpy()
    for probability in probabilities:
        masked = mask_test_modalities(test, probability, seed=seed + int(probability * 1000))
        pred = model.predict(masked[FEATURE_COLS].astype(float))
        metrics = classification_metrics(y_test, pred)
        rows.append({
            "additional_test_time_modality_dropout": probability,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "n_test_examples": metrics["n_test_examples"],
        })
    return pd.DataFrame(rows)
'''
new = '''def evaluate_missingness_stress(
    train: pd.DataFrame,
    test: pd.DataFrame,
    probabilities: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50),
    seed: int = 42,
    model_kind: str = "random_forest",
) -> pd.DataFrame:
    """Evaluate a fixed classical model under added inference-time modality dropout."""
    model = build_classical_model(model_kind, seed=seed)
    model.fit(train[FEATURE_COLS].astype(float), train[TARGET_COL].astype(int))
    rows: list[dict] = []
    y_test = test[TARGET_COL].astype(int).to_numpy()
    for probability in probabilities:
        masked = mask_test_modalities(test, probability, seed=seed + int(probability * 1000))
        pred = model.predict(masked[FEATURE_COLS].astype(float))
        metrics = classification_metrics(y_test, pred)
        rows.append({
            "model": model_kind.replace("_", " ").title(),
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
) -> pd.DataFrame:
    """Evaluate the neural fusion model under added inference-time modality dropout."""
    model, preprocessor, _ = _fit_neural_model(train, validation, epochs, seed)
    rows: list[dict] = []
    y_test = test[TARGET_COL].astype(int).to_numpy()
    for probability in probabilities:
        masked = mask_test_modalities(test, probability, seed=seed + int(probability * 1000))
        x = np.array(
            preprocessor.transform(masked[FEATURE_COLS].to_numpy(dtype=float)),
            dtype=np.float32,
            copy=True,
        )
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(x)).argmax(dim=1).cpu().numpy().astype(int)
        metrics = classification_metrics(y_test, pred)
        rows.append({
            "model": "Neural multimodal fusion",
            "additional_test_time_modality_dropout": probability,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "n_test_examples": metrics["n_test_examples"],
        })
    return pd.DataFrame(rows)
'''
assert old in s
p.write_text(s.replace(old, new))
print("done")
PY
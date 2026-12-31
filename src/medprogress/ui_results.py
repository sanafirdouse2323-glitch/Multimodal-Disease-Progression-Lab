from __future__ import annotations

import math
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from medprogress.data import IMAGE_COLS, TARGET_COL, WEARABLE_COLS
from medprogress.evaluation import compute_transition_metrics


def render_results(result, settings, splits, benchmarks):
    splits = result["splits"]


    benchmarks = result["benchmarks"]
    if result.get("data_mode") == "simple_numbers":
        benchmarks = benchmarks[benchmarks["feature_group"].isin(["Current stage only", "Training majority class"])].copy()
    settings = st.session_state.get("experiment_settings", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("People in this example", f"{len(result['cohort']['patient_id'].unique()):,}")
    c2.metric("Visit-to-visit examples", f"{len(result['examples']):,}")
    c3.metric("Examples checked", f"{len(splits.test):,}")
    neural_f1 = result["neural_metrics"]["macro_f1"]
    c4.metric(
        "Neural model score",
        "Skipped" if math.isnan(neural_f1) else f"{neural_f1 * 100:.0f}%",
    )
    if len(splits.test) < 25:
        st.warning(
            f"Small test partition ({len(splits.test)} visit-pairs): scores on fewer than 25 test examples "
            "fluctuate heavily with the random seed and are for UI exploration only."
        )
    st.caption(
        "The neural model score is its macro-F1 on the held-out test examples. "
        "It is not the accuracy of every model and is not a measure of medical certainty. "
        "The detailed guide above explains each score and result tab."
    )
    scenario_caption = (
        f" · Sample pattern: {settings.get('synthetic_scenario')}"
        if result.get("data_mode") == "synthetic" else ""
    )
    st.caption(
        f"Data source: {settings.get('data_mode', 'Sample data')}{scenario_caption}. "
        "The results are educational examples, not medical predictions."
    )

    progression_tab, modalities_tab, missing_tab, causal_tab, fairness_tab, data_tab = st.tabs([
        "Prediction results",
        "Data groups",
        "Missing information",
        "Practice simulation",
        "Group summaries",
        "My data and downloads",
    ])

    with progression_tab:
        st.subheader("What did the model predict for the next visit?")
        if result.get("data_mode") == "simple_numbers":
            st.write(
                "I use the stage number at one visit to estimate the number recorded at that person's next visit. "
                "This quick example uses only the numbers entered in the table; it does not contain scan or wearable measurements."
            )
        else:
            st.write(
                "I use information from one visit to estimate the stage number recorded at the next observed visit. "
                "The time between visits can vary."
            )
        fusion_rows = benchmarks[
            ((benchmarks["feature_group"] == "Multimodal fusion") &
             (benchmarks["model"].isin([
                 "Random Forest",
                 "Logistic Regression",
                 "Hist Gradient Boosting",
                 "Neural multimodal fusion",
             ])))
            | benchmarks["model"].str.contains("baseline", case=False, na=False)
        ].copy()
        display_rows = fusion_rows.copy()
        if result.get("data_mode") == "simple_numbers":
            display_rows["model"] = display_rows["model"].replace({
                "Neural multimodal fusion": "Neural model",
            })
            display_rows["feature_group"] = display_rows["feature_group"].replace({
                "Multimodal fusion": "Visit and stage numbers only",
            })
        display_rows = display_rows.rename(columns={
            "model": "Method",
            "feature_group": "Data used",
            "accuracy": "Correct predictions",
            "macro_f1": "Balanced score",
            "n_test_examples": "Examples checked",
        })
        display_rows["Correct predictions"] = (display_rows["Correct predictions"] * 100).round(0).astype(int).astype(str) + "%"
        display_rows["Balanced score"] = (display_rows["Balanced score"] * 100).round(0).astype(int).astype(str) + "%"
        st.dataframe(display_rows, use_container_width=True, hide_index=True)
        st.caption("Scores are shown as whole percentages, rounded to the nearest percent.")
        chart_rows = fusion_rows.copy()
        chart_rows["balanced_score_percent"] = chart_rows["macro_f1"] * 100
        if result.get("data_mode") == "simple_numbers":
            chart_rows["model"] = chart_rows["model"].replace({
                "Neural multimodal fusion": "Neural model",
            })
            chart_rows["feature_group"] = chart_rows["feature_group"].replace({
                "Multimodal fusion": "Visit and stage numbers only",
            })
        fig = px.bar(
            chart_rows,
            x="model",
            y="balanced_score_percent",
            color="feature_group",
            barmode="group",
            range_y=[0, 100],
            title="Balanced model score (higher is better)",
        )
        fig.update_yaxes(title="Balanced score", ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)

        actual_stage = splits.test["target_stage"].astype(int).to_numpy()
        current_stage = splits.test["current_stage"].astype(int).to_numpy()
        if result.get("data_mode") == "simple_numbers":
            transition_predictions = {
                "Repeat current stage": current_stage,
            }
        else:
            transition_predictions = {
                "Persistence baseline": current_stage,
                "Random Forest (combined data)": result["random_forest_predictions"],
                "Logistic Regression (combined data)": result["logistic_regression_predictions"],
                "Hist Gradient Boosting (combined data)": result["hist_gradient_boosting_predictions"],
                "Neural multimodal fusion": result["neural_predictions"],
            }
        transition_rows = []
        for model_name, raw_prediction in transition_predictions.items():
            prediction = pd.Series(raw_prediction).to_numpy(dtype=int)
            t_metrics = compute_transition_metrics(actual_stage, current_stage, prediction)
            transition_rows.append({
                "model": model_name,
                "actual stage-change windows": t_metrics["actual_change_windows"],
                "exact next-stage accuracy on changed windows": t_metrics["exact_changed_accuracy"],
                "change-detection precision": t_metrics["change_precision"],
                "change-detection recall": t_metrics["change_recall"],
                "change-detection F1": t_metrics["change_f1"],
            })
        st.subheader("Can the model notice when a stage number changes?")
        st.caption(
            "This table focuses on visits where the stage number changed, rather than relying only on overall correct predictions. "
            "The results are examples from the selected data, not clinical validation."
        )
        transition_display = pd.DataFrame(transition_rows).rename(columns={
            "model": "Method",
            "actual stage-change windows": "Visits where stage changed",
            "exact next-stage accuracy on changed windows": "Exact next-stage accuracy",
            "change-detection precision": "Change detection precision",
            "change-detection recall": "Change detection recall",
            "change-detection F1": "Change detection score",
        })
        for column in (
            "Exact next-stage accuracy",
            "Change detection precision",
            "Change detection recall",
            "Change detection score",
        ):
            transition_display[column] = (transition_display[column] * 100).round(0).astype("Int64").astype(str) + "%"
        st.dataframe(transition_display, use_container_width=True, hide_index=True)
        history = result["training_history"]
        if not history.empty and result.get("data_mode") != "simple_numbers":
            hfig = go.Figure()
            hfig.add_trace(go.Scatter(x=history["epoch"], y=history["train_loss"], mode="lines", name="Training loss"))
            hfig.add_trace(go.Scatter(x=history["epoch"], y=history["validation_macro_f1"], mode="lines", name="Validation macro-F1", yaxis="y2"))
            hfig.update_layout(
                title="Neural fusion training history",
                xaxis_title="Epoch",
                yaxis=dict(title="Training loss"),
                yaxis2=dict(title="Validation macro-F1", overlaying="y", side="right", range=[0, 1]),
                legend=dict(orientation="h"),
            )
            st.plotly_chart(hfig, use_container_width=True)
        if result.get("data_mode") != "simple_numbers":
            st.caption("I select the neural model using validation data. I do not use test labels for training or selection.")

    has_modality_measurements = (
        int(result["cohort"][IMAGE_COLS].notna().sum().sum()) > 0
        or int(result["cohort"][WEARABLE_COLS].notna().sum().sum()) > 0
    )

    with modalities_tab:
        st.subheader("Which kinds of data were included?")
        if result.get("data_mode") == "simple_numbers" or not has_modality_measurements:
            st.info(
                "This dataset contains visit times and stage numbers without scan or wearable-device measurements, "
                "so a comparison across imaging and wearable data groups is not available here. "
                "Use the synthetic demo or upload a CSV with prepared img_ and wear_ features for a multimodal comparison."
            )
        else:
            classic = benchmarks[
                benchmarks["model"].isin(["Random Forest", "Logistic Regression", "Hist Gradient Boosting"])
            ].copy()
            fig = px.bar(
                classic,
                x="feature_group",
                y="macro_f1",
                color="model",
                barmode="group",
                range_y=[0, 1],
                title="Comparison of individual and combined data groups",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(classic, use_container_width=True, hide_index=True)
            st.info("This comparison shows how the selected feature groups behaved in this run. It is not proof of clinical benefit.")

    with missing_tab:
        st.subheader("What happens when some information is missing?")
        if result.get("data_mode") == "simple_numbers" or not has_modality_measurements:
            st.info(
                "This dataset does not include scan or wearable measurements, so this extra missing-information test does not apply. "
                "It is available when a dataset includes the corresponding numerical feature groups."
            )
        else:
            miss = result["missingness"].copy()
            st.write(
                "I train fixed models on the original training data, then hide additional image or wearable values during testing "
                "under both uniform random (MCAR) and severity-dependent (MAR) dropout without retraining."
            )
            st.dataframe(miss, use_container_width=True, hide_index=True)
            fig = px.line(
                miss,
                x="additional_test_time_modality_dropout",
                y="macro_f1",
                color="model",
                facet_col="mechanism" if "mechanism" in miss.columns else None,
                markers=True,
                range_y=[0, 1],
                title="Model score as more feature information is hidden (MCAR vs. severity-dependent MAR)",
            )
            fig.update_xaxes(title="Base dropout rate")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This is a controlled software test, not proof that a model is robust to missing real-world information.")

    with causal_tab:
        st.subheader("Separate practice example: estimating a known effect")
        if result.get("data_mode") == "simple_numbers":
            st.info(
                "This is an optional research-methods exercise using a separate artificial dataset. "
                "It is not based on the simple visit numbers you entered, so I have kept its technical calculations out of this beginner-friendly view."
            )
        else:
            causal = result["causal"]
            st.info(
                "This practice simulation uses its own synthetic dataset. "
                "It does not use your uploaded or entered progression data."
            )
            st.write(
                "I use a separate artificial dataset in this tab. The example includes a known effect so I can compare different estimates. "
                "I do not calculate these estimates from the visit numbers or spreadsheet you supplied."
            )
            causaltable = pd.DataFrame([
                {"method": "Known simulated effect", "estimated effect": causal["known_simulated_effect"]},
                {"method": "Unadjusted treated-minus-control", "estimated effect": causal["naive_difference"]},
                {"method": "Adjusted linear regression", "estimated effect": causal["adjusted_regression"]},
                {"method": "Inverse-probability weighting", "estimated effect": causal["inverse_probability_weighting"]},
            ])
            st.dataframe(causaltable, use_container_width=True, hide_index=True)
            fig = px.bar(causaltable, x="method", y="estimated effect", title="Synthetic causal-effect estimates (outcome units)")
            fig.add_hline(y=causal["known_simulated_effect"], line_dash="dash", annotation_text="Known simulated effect")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                f"Simulated sample size: {causal['n']:,}. Estimated propensity-score range: "
                f"{causal['propensity_min']:.3f}–{causal['propensity_max']:.3f}. "
                f"Max covariate SMD before IPW: {causal['max_smd_before_ipw']:.3f}, after IPW: {causal['max_smd_after_ipw']:.3f}. "
                f"Effective sample size (ESS): treated {causal['ess_treated']:.0f}, control {causal['ess_control']:.0f}. "
                "I use this exercise to check estimator behaviour when the data-generating assumptions are known. It does not establish causal identification in real clinical data."
            )

    with fairness_tab:
        st.subheader("How did results differ between groups?")
        if result.get("data_mode") == "simple_numbers":
            st.info(
                "The simple number sheet does not include age or group information, so this comparison is not available for this example."
            )
        else:
            st.dataframe(result["fairness"], use_container_width=True, hide_index=True)
            st.warning(
                "I treat these group summaries as descriptive, not as evidence of fairness. "
                "They require suitable group definitions, enough examples, uncertainty estimates, and external validation before research conclusions."
            )

    with data_tab:
        st.subheader("Your visit information")
        if result.get("data_mode") == "simple_numbers":
            st.dataframe(
                result["cohort"][["patient_id", "time_months", "current_stage"]].head(30),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.dataframe(result["cohort"].head(20), use_container_width=True, hide_index=True)
        st.subheader("Visit-to-visit examples")
        if result.get("data_mode") == "simple_numbers":
            example_columns = ["patient_id", "time_months", "next_interval_months", "current_stage", "target_stage"]
            examples_display = result["examples"][example_columns].rename(columns={
                "patient_id": "Person number",
                "time_months": "Current visit month",
                "next_interval_months": "Months to next visit",
                "current_stage": "Current stage number",
                "target_stage": "Next stage number",
            })
            st.dataframe(examples_display.head(20), use_container_width=True, hide_index=True)
        else:
            st.dataframe(result["examples"].head(20), use_container_width=True, hide_index=True)
        st.write("**Split sizes (forecast windows)**")
        split_sizes = pd.DataFrame([
            {"split": name, "patients": int(frame["patient_id"].nunique()), "forecast windows": len(frame)}
            for name, frame in [("Train", splits.train), ("Validation", splits.validation), ("Test", splits.test)]
        ])
        st.dataframe(split_sizes, use_container_width=True, hide_index=True)
        st.download_button(
            "Download benchmark metrics (CSV)",
            data=benchmarks.to_csv(index=False).encode("utf-8"),
            file_name="benchmark_metrics.csv",
            mime="text/csv",
        )
        prediction_export = splits.test[
            ["patient_id", "time_months", "next_interval_months", "current_stage", "target_stage"]
        ].copy()
        prediction_export["random_forest_fused_prediction"] = result["random_forest_predictions"]
        prediction_export["logistic_regression_fused_prediction"] = result["logistic_regression_predictions"]
        prediction_export["hist_gradient_boosting_fused_prediction"] = result["hist_gradient_boosting_predictions"]
        prediction_export["neural_fusion_prediction"] = result["neural_predictions"]
        st.download_button(
            "Download held-out predictions (CSV)",
            data=prediction_export.to_csv(index=False).encode("utf-8"),
            file_name="held_out_predictions.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download experiment summary (JSON)",
            data=json.dumps({
                "settings": settings,
                "software_versions": result["software_versions"],
                "split_sizes": split_sizes.to_dict(orient="records"),
                "benchmarks": benchmarks.to_dict(orient="records"),
                "neural_metrics": {
                    "n_test_examples": result["neural_metrics"]["n_test_examples"],
                    "accuracy": result["neural_metrics"]["accuracy"],
                    "macro_f1": result["neural_metrics"]["macro_f1"],
                },
                "causal_simulation": result["causal"],
                "data_mode": result.get("data_mode", "synthetic"),
                "disclaimer": (
                    "Progression results use artificial sample data; not medical evidence."
                    if result.get("data_mode") == "synthetic"
                    else (
                        "Progression results use simple stage numbers entered in the dashboard; no scan or wearable measurements were supplied. "
                        "The separate practice simulation uses its own synthetic data. Neither establishes clinical validity."
                        if result.get("data_mode") == "simple_numbers"
                        else "Progression results use the uploaded CSV; the separate practice simulation uses synthetic data. "
                             "Neither establishes clinical validity."
                    )
                ),
            }, indent=2, default=float).encode("utf-8"),
            file_name="experiment_summary.json",
            mime="application/json",
        )

    st.markdown("---")
    with st.container(border=True):
        st.subheader("Start here: how this demo works")
        st.write(
            "The results above show what the models did with the data you selected. "
            "Use this quick guide to understand the steps and what the scores do—and do not—tell you."
        )
        guide_columns = st.columns(4)
        with guide_columns[0]:
            st.markdown("**1. Choose your data**")
            st.write("You are welcome to begin with the pre-filled simple-number table, then explore the synthetic example or upload a prepared CSV.")
        with guide_columns[1]:
            st.markdown("**2. Check the settings**")
            st.write("The simple-number example starts with 30 artificial rows. The Synthetic demo starts with 400 artificial people. You may adjust the available settings in the centre panel.")
        with guide_columns[2]:
            st.markdown("**3. Run and explore**")
            st.write("Please select the run button, then explore the six result tabs for predictions, data groups, missing information, summaries, and downloads.")
        with guide_columns[3]:
            st.markdown("**4. Interpret carefully**")
            st.write("A next-visit prediction estimates the category recorded at the next visit. Please interpret the scores as results from this demonstration, not as evidence of medical accuracy.")
        st.caption(
            "This is an educational software demonstration, not a medical tool. The sample data are artificial. "
            "Stage codes 0–3 are generic categories, not diagnoses or a validated medical scale."
        )
        st.markdown(
            "[Project overview](https://github.com/sanafirdouse2323-glitch/Multimodal-Disease-Progression-Lab) · "
            "[Data and results guide](https://github.com/sanafirdouse2323-glitch/Multimodal-Disease-Progression-Lab/blob/main/DATA_AND_RESULTS_GUIDE.md) · "
            "[Methods and limits](https://github.com/sanafirdouse2323-glitch/Multimodal-Disease-Progression-Lab/blob/main/METHODS_AND_LIMITATIONS.md) · "
            "[CSV upload guide](https://github.com/sanafirdouse2323-glitch/Multimodal-Disease-Progression-Lab/blob/main/UPLOAD_DATA_GUIDE.md)"
        )

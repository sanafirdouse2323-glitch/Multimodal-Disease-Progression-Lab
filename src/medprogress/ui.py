from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

from medprogress.data import (  # noqa: E402
    IMAGE_COLS,
    TARGET_COL,
    UPLOAD_TEMPLATE_COLUMNS,
    WEARABLE_COLS,
    create_forecast_examples,
    empty_upload_template,
    make_synthetic_cohort,
    prepare_uploaded_cohort,
    read_uploaded_csv,
)
from medprogress.experiment import run_experiment  # noqa: E402
from medprogress.simple_input import (  # noqa: E402
    PERSON_COLUMN,
    STAGE_COLUMNS,
    make_simple_stage_table,
    simple_table_to_cohort,
)
from medprogress.ui_results import render_results  # noqa: E402

st.set_page_config(
    page_title="Multimodal Disease Progression Lab",
    page_icon="🧬",
    layout="wide",
)

@st.cache_data(show_spinner=False)
def synthetic_preview_rows(scenario: str) -> pd.DataFrame:
    """Return a stable, generated example showing current-to-next-visit records."""
    sample_cohort = make_synthetic_cohort(n_patients=30, seed=42, scenario=scenario)
    sample_examples = create_forecast_examples(sample_cohort)
    first_person = sample_examples["patient_id"].iloc[0]
    preview_columns = [
        "patient_id",
        "time_months",
        "next_interval_months",
        "current_stage",
        "target_stage",
        "lab_a",
        "lab_b",
        "img_0",
        "img_1",
        "wear_0",
        "wear_1",
        "image_missing",
        "wearable_missing",
    ]
    return sample_examples.loc[
        sample_examples["patient_id"].eq(first_person), preview_columns
    ].head(5).copy()



st.markdown(
    """
    <style>
      .block-container { max-width: 1220px; padding-top: 2rem; padding-bottom: 3rem; }
      h1 { text-align: center; letter-spacing: -0.035em; }
      .intro-copy { max-width: 850px; margin: 0 auto 1rem auto; text-align: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Multimodal Disease Progression Lab")
st.markdown(
    """
    <div class="intro-copy">
      <p><strong>Explore how a few simple numbers can describe changes from one visit to the next.</strong></p>
      <p>You can try the prepared example, enter whole numbers, or upload a spreadsheet.</p>
      <p>The explanations on this page describe the data, the analysis steps, and how to read each result.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info(
    "This is an educational demonstration, not a medical tool. "
    "The examples use artificial data. Please do not enter names, medical record numbers, or confidential health information."
)

with st.container(border=True):
    st.subheader("A simple way to explore this project")
    st.write(
        "Thank you for taking a look at this demonstration. You are welcome to begin with "
        "a small example and then move on to the more advanced multimodal example."
    )
    demo_steps = st.columns(2)
    with demo_steps[0]:
        st.markdown("**Step 1 — Begin with a few simple numbers**")
        st.write(
            "Please start with **Enter simple numbers** below. Each row represents one example person, "
            "with a stage number at months 0, 6, and 12. The table is already filled in, so you can "
            "select **Run with my numbers** without preparing a file."
        )
    with demo_steps[1]:
        st.markdown("**Step 2 — Explore the multimodal example**")
        st.write(
            "After trying the simple example, please select **Synthetic demo**. This second example "
            "introduces generated imaging-related, wearable-style, and clinical/temporal features, "
            "then compares different machine-learning models."
        )
    st.markdown("**A small example**")
    simple_preview = pd.DataFrame([
        {"Person": 1, "Month 0": 0, "Month 6": 0, "Month 12": 0},
        {"Person": 2, "Month 0": 0, "Month 6": 1, "Month 12": 1},
        {"Person": 3, "Month 0": 1, "Month 6": 1, "Month 12": 2},
        {"Person": 4, "Month 0": 1, "Month 6": 2, "Month 12": 2},
        {"Person": 5, "Month 0": 2, "Month 6": 2, "Month 12": 3},
        {"Person": 6, "Month 0": 3, "Month 6": 3, "Month 12": 3},
    ])
    st.dataframe(simple_preview, use_container_width=True, hide_index=True)
    st.caption(
        "These are artificial examples. The numbers 0–3 are generic category labels, "
        "not diagnoses or a recognised medical scale."
    )

with st.container(border=True):
    st.markdown("**A personal note from me**")
    st.write(
        "I prepared this initial demonstration in a relatively short period, using my current "
        "understanding of machine learning and AI. I recognise that my knowledge is still developing "
        "and that I have much more to learn. I would be sincerely grateful for an opportunity to receive "
        "research guidance, strengthen my skills, and contribute to your research group's work. "
        "Thank you very much for taking the time to explore my work."
    )

# Keep the data source, template download, and experiment controls together
# in the centre of the page so visitors do not need to look in the sidebar.
left_gutter, centre_panel, right_gutter = st.columns([1, 3.6, 1])
with centre_panel:
    with st.container(border=True):
        st.markdown("### Data source")
        st.caption(
            "The simple-number example is selected first. After trying it, you can switch to Synthetic demo "
            "for a more advanced example, or choose Upload CSV if you already have a prepared file."
        )

        source_choice = st.radio(
            "Choose a starting point",
            ["Enter simple numbers", "Synthetic demo", "Upload CSV"],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
            key="data_source_mode",
        )
        st.download_button(
            "Download empty CSV template",
            data=empty_upload_template().to_csv(index=False).encode("utf-8"),
            file_name="longitudinal_upload_template.csv",
            mime="text/csv",
            use_container_width=True,
            help=(
                "A blank, header-only template for a detailed visit-by-visit CSV. "
                "Use it when you choose Upload CSV."
            ),
        )
        st.caption(
            "The empty template is for detailed visit data. To begin without preparing a file, "
            "please use Enter simple numbers or Synthetic demo."
        )

        st.markdown("---")
        st.markdown("### Experiment settings")
        st.caption("The default settings are suitable for a first run. You can adjust them here.")

        seed_column, epochs_column, sample_column = st.columns(3)
        with seed_column:
            seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=99999,
                value=42,
                step=1,
                help="Keeps a run reproducible when the same data and settings are used.",
            )
        with epochs_column:
            epochs = st.slider(
                "Model training rounds",
                min_value=5,
                max_value=40,
                value=20,
                step=5,
                help="More rounds take longer; the default is enough for this demonstration.",
            )

        patient_count = 400
        synthetic_scenario = "progression_signal"
        if source_choice == "Synthetic demo":
            with sample_column:
                patient_count = st.slider(
                    "Number of sample people",
                    min_value=120,
                    max_value=800,
                    value=400,
                    step=40,
                    help="This changes the size of the artificial sample, not real patient data.",
                )
            scenario_labels = {
                "Example with a pattern (recommended)": "progression_signal",
                "Example without an extra pattern": "no_signal",
                "More difficult example": "difficult",
            }
            selected_scenario_label = st.selectbox(
                "Sample data pattern",
                options=list(scenario_labels),
                index=0,
                help="These are artificial test settings, not medical facts.",
            )
            synthetic_scenario = scenario_labels[selected_scenario_label]
        else:
            with sample_column:
                st.markdown("**People in your data**")
                st.caption("This is set automatically from your table or uploaded CSV.")

source_to_mode = {
    "Synthetic demo": "Synthetic demo",
    "Enter simple numbers": "Simple numbers",
    "Upload CSV": "Upload CSV",
}
data_source = source_to_mode[source_choice]

raw_uploaded_frame = None
uploaded_cohort = None
simple_cohort = None
uploaded_file = None
uploaded_simple = False
upload_error = None
simple_error = None
simple_table = None
uploaded_signature = "no-file"

if data_source == "Synthetic demo":
    st.subheader("Ready-to-use sample")
    st.markdown(
        "I have prepared an artificial example for you. No file or personal information is needed. "
        "Use the default settings to see how the dashboard works."
    )
    st.success("Sample data are ready. These are generated example records, not real people.")

elif data_source == "Simple numbers":
    st.subheader("Enter a few whole numbers")
    st.markdown(
        "Each row is one person. Enter the stage number recorded at month 0, month 6, and month 12. "
        "The example is already filled in, so you can run it first or change the numbers."
    )
    st.caption(
        "Use whole numbers only—no decimal points. Stage numbers must be 0, 1, 2, or 3. "
        "They are category labels for this demonstration, not diagnoses or a universal measure of health."
    )
    simple_table = st.data_editor(
        make_simple_stage_table(),
        key="simple_number_table",
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config={
            PERSON_COLUMN: st.column_config.NumberColumn(
                "Person number",
                help="Use a different positive whole number for each person.",
                min_value=1,
                max_value=9999,
                step=1,
                format="%d",
            ),
            STAGE_COLUMNS[0]: st.column_config.NumberColumn(
                "Stage at month 0",
                min_value=0,
                max_value=3,
                step=1,
                format="%d",
            ),
            STAGE_COLUMNS[1]: st.column_config.NumberColumn(
                "Stage at month 6",
                min_value=0,
                max_value=3,
                step=1,
                format="%d",
            ),
            STAGE_COLUMNS[2]: st.column_config.NumberColumn(
                "Stage at month 12",
                min_value=0,
                max_value=3,
                step=1,
                format="%d",
            ),
        },
    )
    try:
        simple_cohort = simple_table_to_cohort(simple_table)
        st.success(
            f"Your table is ready: {simple_cohort['patient_id'].nunique()} people and "
            f"{len(simple_cohort)} visit records."
        )
    except ValueError as exc:
        simple_error = str(exc)
        st.warning(simple_error)

    st.info(
        "This quick-entry option uses only visit times and stage numbers. It does not include scan measurements "
        "or wearable-device measurements. For a full multimodal comparison, use the spreadsheet option with "
        "numerical features that have already been prepared.",
        icon="ℹ️",
    )
    blank_number_sheet = pd.DataFrame({
        PERSON_COLUMN: list(range(1, 11)),
        STAGE_COLUMNS[0]: [pd.NA] * 10,
        STAGE_COLUMNS[1]: [pd.NA] * 10,
        STAGE_COLUMNS[2]: [pd.NA] * 10,
    })
    st.download_button(
        "Download a blank number sheet",
        data=blank_number_sheet.to_csv(index=False).encode("utf-8"),
        file_name="simple_stage_numbers_template.csv",
        mime="text/csv",
        help="A simple four-column sheet with one row per person.",
    )

elif data_source == "Upload CSV":
    st.subheader("Upload an existing spreadsheet")
    st.markdown(
        "You can upload the simple four-column number sheet from the previous option, "
        "or a detailed visit-by-visit CSV. The detailed format uses patient_id, time_months, "
        "and current_stage, with optional numerical feature columns."
    )
    st.warning(
        "This public website receives the file you upload. Do not upload names, dates of birth, "
        "medical record numbers, identifiable health records, confidential information, or data "
        "you are not authorised to use."
    )
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        max_upload_size=20,
        help="Maximum file size: 20 MB.",
    )
    st.caption(
        "Need a blank file? Use **Download empty CSV template** in the Data source panel above. "
        "It contains the column names for a detailed visit-by-visit spreadsheet."
    )
    if uploaded_file is not None:
        upload_bytes = uploaded_file.getvalue()
        uploaded_signature = hashlib.sha256(upload_bytes).hexdigest()
        try:
            raw_uploaded_frame = read_uploaded_csv(upload_bytes)
            is_simple_number_sheet = all(
                column in raw_uploaded_frame.columns
                for column in (PERSON_COLUMN, *STAGE_COLUMNS)
            )
            if is_simple_number_sheet:
                uploaded_cohort = simple_table_to_cohort(raw_uploaded_frame)
                uploaded_simple = True
            else:
                uploaded_cohort = prepare_uploaded_cohort(raw_uploaded_frame)
            n_uploaded_patients = int(uploaded_cohort["patient_id"].nunique())
            st.success(
                f"File checks passed: {n_uploaded_patients} people and {len(uploaded_cohort)} visit records."
            )
            if uploaded_simple:
                st.info(
                    "I recognised the simple number sheet. This run uses visit times and stage numbers only; "
                    "it does not include scan or wearable-device measurements."
                )
            original_columns = {str(column).strip() for column in raw_uploaded_frame.columns}
            recognised_columns = (
                {PERSON_COLUMN, *STAGE_COLUMNS}
                if uploaded_simple
                else set(UPLOAD_TEMPLATE_COLUMNS)
            )
            ignored_columns = sorted(original_columns - recognised_columns)
            if ignored_columns:
                st.warning(
                    "These extra columns are not used and will be ignored: "
                    + ", ".join('"' + column + '"' for column in ignored_columns)
                )
            image_values = int(uploaded_cohort[IMAGE_COLS].notna().sum().sum())
            wearable_values = int(uploaded_cohort[WEARABLE_COLS].notna().sum().sum())
            if not uploaded_simple and image_values == 0:
                st.info("No imaging-related numbers were supplied. The image feature group will be empty.")
            if not uploaded_simple and wearable_values == 0:
                st.info("No wearable-related numbers were supplied. The wearable feature group will be empty.")
            if n_uploaded_patients < 30:
                st.warning("This is a small sample. Results may be unstable and should be treated as exploratory.")
            st.caption(
                "The file checks confirm its structure only. They do not confirm medical suitability or scientific validity."
            )
        except Exception as exc:
            upload_error = f"{type(exc).__name__}: {exc}"
            st.error(f"I could not read this spreadsheet: {upload_error}")
            st.caption("Check the required column names and number formats, then try again.")

# A stable input signature prevents results from an older source or edited table being shown.
if data_source == "Synthetic demo":
    current_input_key = f"synthetic-demo:{synthetic_scenario}"
elif data_source == "Simple numbers":
    table_text = simple_table.to_csv(index=False) if simple_table is not None else "no-table"
    simple_signature = hashlib.sha256(table_text.encode("utf-8")).hexdigest()
    current_input_key = f"simple-numbers:{simple_signature}"
else:
    current_input_key = f"uploaded-csv:{uploaded_signature}"

if st.session_state.get("_experiment_input_key") != current_input_key:
    st.session_state.pop("experiment_result", None)
    st.session_state.pop("experiment_settings", None)
    st.session_state["_experiment_input_key"] = current_input_key

if data_source == "Upload CSV" and uploaded_file is None:
    st.info("Choose a CSV file above, or start with Enter simple numbers if you do not have a spreadsheet.")

run_cohort = simple_cohort if data_source == "Simple numbers" else uploaded_cohort
can_run = data_source == "Synthetic demo" or run_cohort is not None

with st.expander("See an example of the data used in this experiment", expanded=False):
    if data_source == "Synthetic demo":
        st.write(
            "The table below is generated by the same synthetic-data code used by the experiment. "
            "It shows one artificial participant's current visit and the stage code recorded at the next visit."
        )
        preview = synthetic_preview_rows(synthetic_scenario).rename(columns={
            "patient_id": "Example person",
            "time_months": "Current visit month",
            "next_interval_months": "Months to next visit",
            "current_stage": "Current stage code",
            "target_stage": "Next-visit target code",
            "lab_a": "Synthetic lab A",
            "lab_b": "Synthetic lab B",
            "img_0": "Synthetic image feature 0",
            "img_1": "Synthetic image feature 1",
            "wear_0": "Synthetic wearable feature 0",
            "wear_1": "Synthetic wearable feature 1",
            "image_missing": "Image group missing",
            "wearable_missing": "Wearable group missing",
        })
        st.dataframe(preview, use_container_width=True, hide_index=True)
        st.caption(
            "Preview settings: 30 generated people, seed 42. This is a stable illustration of the selected "
            "scenario and may not be the same sample produced by your experiment settings. "
            "The image and wearable columns are artificial numerical feature slots, not scans or sensor recordings."
        )
    elif data_source == "Simple numbers":
        st.write(
            "Each row in the table is one person, and the three stage columns become visits at months 0, 6, and 12. "
            "The pre-filled values are examples and can be edited."
        )
        if simple_table is not None:
            st.dataframe(simple_table.head(8), use_container_width=True, hide_index=True)
        st.caption(
            "This input contains visit times and generic stage codes only. It does not contain imaging or wearable measurements."
        )
    else:
        st.write(
            "The detailed CSV has one row per participant visit. The required fields are patient_id, "
            "time_months, and current_stage. Optional numerical fields include age_years, sex_binary, "
            "lab_a, lab_b, img_0 through img_7, and wear_0 through wear_5."
        )
        st.caption(
            "The img_ and wear_ columns must contain numerical features that have already been prepared. "
            "The uploader does not read raw medical images or raw wearable sensor streams."
        )

with st.expander("Full guide: data fields, processing, models, and result meanings", expanded=False):
    guide_path = ROOT / "DATA_AND_RESULTS_GUIDE.md"
    if guide_path.exists():
        st.markdown(guide_path.read_text(encoding="utf-8"))
    else:
        st.error("The data and results guide is not available in this application build.")

button_labels = {
    "Synthetic demo": "Run sample experiment",
    "Simple numbers": "Run with my numbers",
    "Upload CSV": "Run on my spreadsheet",
}
run_clicked = st.button(
    button_labels[data_source],
    type="primary",
    use_container_width=True,
    disabled=not can_run,
)

if run_clicked:
    with st.spinner(
        "Preparing the sample and running the models…"
        if data_source == "Synthetic demo"
        else "Checking the numbers and running the models…"
    ):
        try:
            if data_source == "Synthetic demo":
                experiment_result = run_experiment(
                    n_patients=int(patient_count),
                    seed=int(seed),
                    epochs=int(epochs),
                    scenario=synthetic_scenario,
                )
            else:
                experiment_result = run_experiment(
                    seed=int(seed),
                    epochs=int(epochs),
                    cohort=run_cohort,
                    simple_numbers=(data_source == "Simple numbers" or uploaded_simple),
                )
                if data_source == "Simple numbers" or uploaded_simple:
                    experiment_result["data_mode"] = "simple_numbers"
            st.session_state["experiment_result"] = experiment_result
            st.session_state["experiment_settings"] = {
                "data_mode": (
                    "Sample data"
                    if data_source == "Synthetic demo"
                    else "Numbers in the simple sheet"
                    if data_source == "Simple numbers" or uploaded_simple
                    else "Uploaded spreadsheet"
                ),
                "patient_count": int(experiment_result["cohort"]["patient_id"].nunique()),
                "seed": int(seed),
                "neural_epochs": int(epochs),
                "synthetic_scenario": experiment_result.get("synthetic_scenario"),
            }
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"The experiment could not finish: {type(exc).__name__}: {exc}")
            st.exception(exc)

result = st.session_state.get("experiment_result")
if result is None:
    if data_source == "Simple numbers" and simple_table is not None:
        st.subheader("Your number table")
        st.caption("The table above is the input. The program turns each person into three visit records.")
    elif data_source == "Upload CSV" and uploaded_cohort is not None:
        st.subheader("Spreadsheet preview")
        st.dataframe(uploaded_cohort.head(10), use_container_width=True, hide_index=True)
    else:
        st.markdown("### Ready when you are")
        st.write("Choose a data source above, then use the button to run the example.")
    st.stop()


splits = result["splits"]
benchmarks = result["benchmarks"]
render_results(result, None, splits, benchmarks)

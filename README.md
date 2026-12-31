# Multimodal Disease Progression Lab

**Live interactive demo:** https://multimodal-disease-progression-lab.onrender.com  
**GitHub repository:** https://github.com/sanafirdouse2323-glitch/Multimodal-Disease-Progression-Lab

**Data and results guide:** [DATA_AND_RESULTS_GUIDE.md](DATA_AND_RESULTS_GUIDE.md) — explains the generated data, CSV fields, model inputs, evaluation metrics, result tabs, and downloads.  
**How this project fits with my other work:** [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) — explains the three related repositories and what I have included in each.

I started this project to work through some of the machine-learning questions that interest me in disease-progression research. It lets me try out a workflow using imaging-related numerical features, wearable-style numerical features, and clinical or visit-level information to predict the stage recorded at a participant's next visit. I have kept the project as a research and learning exercise, and I describe the parts that still need work below.

The dashboard introduces the examples in two steps. Visitors are invited to begin with **Enter simple numbers**, which opens a pre-filled table of 30 artificial examples and runs with one click. They can then select **Synthetic demo** to explore generated imaging-related, wearable-style, and clinical/temporal features. **Upload CSV** remains available for visitors who already have a prepared dataset. The data-source choices, template download, and experiment settings are grouped in the centre of the page.

The default experience uses entirely synthetic data. I do not claim that the synthetic data represent a real disease, that the generated relationships are medically established, or that the models are ready for clinical use.

> **Important:** This is a research and learning prototype, not a diagnostic, prognostic, or treatment tool. The hosted website is public and receives uploaded files. Do not upload identifiable, confidential, or unauthorised health information. The app does not accept raw MRI, X-ray, image, or wearable sensor files.

## How this repository fits with my other two projects

I have also worked on two smaller repositories related to this topic. I keep them separate because each one was built for a different purpose; they are not connected parts of this application.

- [Multimodal Disease-Progression Prototype 2](https://github.com/sanafirdouse2323-glitch/multimodal-disease-progression-prototype-2) is a standalone PyTorch example. I use it to focus on the separate feature-group encoders and the neural fusion model.
- [Multimodal progression basic demo](https://github.com/sanafirdouse2323-glitch/multimodal-progression-basic) is a small Python project with separate simulated experiments on multimodal fusion, sparse longitudinal data, causal estimation, missing modalities, and subgroup comparisons.

The three repositories use different synthetic data and different experiment setups. Their results should not be combined or compared as if they came from one experiment. I use this Lab as the main demonstration, and the other two projects as supporting examples when I need to explain a particular implementation or experiment. I have described the differences in more detail in [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

## What I built

The project contains an interactive Streamlit dashboard and a Python experiment pipeline. I organised the workflow around five methods-oriented themes:

1. **Multimodal learning:** comparing imaging-related, wearable-style, and clinical/temporal feature groups individually and together.
2. **Longitudinal progression:** using causal visit histories, prior-stage trajectory features, and the target visit horizon (`next_interval_scaled`) to predict the stage label at the next observed visit.
3. **Missing-modality analysis:** examining what happens when an imaging or wearable feature group is additionally masked at evaluation time under both uniform random (MCAR) and severity-dependent (MAR) dropout for fixed Random Forest, Logistic Regression, Hist Gradient Boosting, and longitudinal neural models.
4. **Synthetic causal-effect estimation:** comparing unadjusted, adjusted-regression, and IPW estimators against a known synthetic effect, alongside covariate balance (max SMD before/after IPW) and Effective Sample Size (ESS).
5. **Descriptive subgroup evaluation:** reporting model metrics for the available age and numeric group-code subgroups.

These themes describe the software demonstrations in this repository. They are not claims that I have established a clinical method or validated a medical model.

## What the application does

I designed the dashboard so that a visitor can start without supplying a dataset.

| Area | What I implemented |
|---|---|
| Synthetic data | Generates artificial participants with multiple visits, stage labels, feature groups, irregular visit gaps, and configurable missingness. |
| Scenario selection | Provides a negative-control scenario, a scenario with a deliberately planted noisy progression signal, and a more difficult low-signal/high-missingness scenario. |
| CSV input | Validates a visit-level table containing participant IDs, visit times, stage labels, and optional numerical features. |
| Progression models | Compares Random Forest, Logistic Regression, Hist Gradient Boosting, a longitudinal GRU multimodal fusion model, and simpler baselines. |
| Modality comparison | Evaluates imaging-related, wearable-style, clinical/temporal, and fused feature groups. |
| Missing-data stress test | Applies additional inference-time MCAR and severity-dependent MAR modality dropout to fixed Random Forest, Logistic Regression, Hist Gradient Boosting, and longitudinal neural models. |
| Causal simulation | Compares unadjusted, adjusted-regression, and inverse-probability-weighted estimates against a known synthetic effect, with covariate balance (SMD) and ESS diagnostics. |
| Subgroup evaluation | Reports descriptive metrics by available age groups and numeric group codes. |
| Exports | Provides benchmark metrics, held-out predictions, an experiment-summary JSON file, and a blank CSV template. |

## Start with a few whole numbers

For visitors who are new to research datasets, I provide a simple, pre-filled number-entry example as the recommended first step on the homepage. After exploring it, visitors can switch to the synthetic multimodal example.

1. Choose **Enter simple numbers** in the centre of the page.
2. Each row represents one person. Enter the stage number at month 0, month 6, and month 12.
3. Use whole numbers only. The allowed stage labels are 0, 1, 2, and 3; decimal points are not needed.
4. The example starts with 30 artificial rows. You can edit the values, add rows, or download a blank four-column number sheet.
5. Select **Run with my numbers** to run the example.

The stage numbers are generic category labels. They are not diagnoses, disease severity levels, or a validated medical scale. This quick-entry route uses visit times and stage labels only. It does **not** create scan measurements or wearable-device measurements, so it is not a full multimodal experiment. The same four-column sheet can also be uploaded using **Upload CSV**.

The data-source choices, empty CSV template download, and experiment settings are grouped together in the centre of the homepage, so visitors do not need to use a sidebar. After an experiment runs, a plain-language **Start here: how this demo works** guide appears below the results. The detailed CSV option is for users who already have a longitudinal visit table and, where relevant, pre-computed numerical image or wearable features.

The dashboard also provides separate views for prediction results, data-group comparisons, missing-information checks, a practice simulation, group summaries, and data downloads. On the simple-number route, it clearly marks analyses that cannot be run because scan, wearable, or subgroup information was not supplied. The held-out prediction export includes the Random Forest, Logistic Regression, and neural-model predictions.

## How I define the prediction task

Each participant has a sequence of visits. For a given visit, the model receives features recorded at that visit and predicts the stage label recorded at the participant's next observed visit.

For example, if the stage code is 1 at month 6 and the next recorded stage code is 2 at month 12, the month-6 example has target label 2. The time between visits can vary. I therefore describe this as **next-observed-visit classification**, not a fixed 6-month, 12-month, or other fixed-horizon forecast.

The stage labels 0, 1, 2, and 3 are generic codes in this prototype. Their meaning depends on the mapping chosen by whoever supplies a dataset. The software does not define or validate a medical staging system.

I split data by participant, rather than randomly splitting individual visit rows. The default split is 60% training participants, 20% validation participants, and 20% test participants. This keeps visits belonging to one participant in one partition. For the neural model, I fit imputation and standardisation values using the training partition only. I select the neural checkpoint using validation macro-F1; I do not use test labels for training or checkpoint selection.

## The three synthetic scenarios

I added three controlled scenarios so that the software can be examined under different artificial data-generating assumptions.

| Scenario | What I simulate | What the scenario is for |
|---|---|---|
| **progression_signal** (default) | A hidden patient-level tendency influences the probability of an upward stage transition. I encode that tendency noisily in generated imaging-related, wearable-style, and laboratory features. The hidden value itself is not supplied to the models. | Tests whether a model can recover a deliberately planted, noisy relationship. |
| **no_signal** | Stage transitions follow stage-dependent random rules, without a patient-specific progression tendency being reflected in the measurements. | Acts as a negative control. A learned model should not be assumed to outperform persistence. |
| **difficult** | I weaken the planted feature signals, increase measurement noise, and raise imaging and wearable modality missingness. | Tests the pipeline under a deliberately harder synthetic setting. |

These are software test conditions. The planted relationship is an assumption in my generator, not a known medical mechanism. A model's ability to detect a relationship in this simulation does not demonstrate that the relationship exists in real patients.

## Models and baselines

I compare the following approaches:

- **Persistence baseline:** predicts that the next stage will equal the current stage.
- **Majority-class baseline:** predicts the most common next-stage class in the training data.
- **Random Forest:** fits separate models to each feature group and to the combined feature set.
- **Logistic Regression:** provides the same feature-group comparisons using a linear classifier.
- **Hist Gradient Boosting:** provides a native missing-value-aware gradient-boosted tree baseline across the same feature groups.
- **Longitudinal neural multimodal fusion (`LongitudinalFusionNet`):** uses modality-gated residual encoders (with `LayerNorm`), a GRU over causal patient visit sequences, a current-stage skip connection, and a combined class-weighted cross-entropy + ordinal SmoothL1 loss.

I report accuracy and macro-F1. Accuracy measures the fraction of correct predictions. Macro-F1 calculates F1 for each of the four stage labels and averages the class scores equally, so performance on less common labels is not hidden by the largest class.

I also report exact next-stage accuracy on test windows where the stage actually changed, together with precision, recall, and F1 for detecting whether any stage change occurred. I added these measures because an overall score can look high when most next-visit labels stay unchanged.

## What the current synthetic evaluation shows

I re-ran the repeated-seed evaluator on the prior tabular neural-model architecture using 5,000 synthetic participants per run, 10 seeds per scenario, 10 neural training epochs, and 200 patient-bootstrap replicates for each model/run comparison (prior to adding the 26 longitudinal/horizon features, GRU sequence model, and `HistGradientBoostingClassifier`). The following are the mean **overall accuracy** values reported by that snapshot:

| Scenario | Persistence | Random Forest (multimodal) | Logistic Regression (multimodal) | Neural multimodal fusion |
|---|---:|---:|---:|---:|
| progression_signal | 84.48% | 83.89% | 84.48% | 84.56% |
| no_signal | 85.29% | 85.29% | 85.29% | 85.28% |
| difficult | 84.48% | 84.38% | 84.48% | 84.48% |

**My interpretation:** with 5,000 patients per run, the three multimodal models are now **essentially at parity** with the persistence baseline on mean overall accuracy. The neural model (84.56 % / 85.28 % / 84.48 %) no longer performs substantially worse; it matches or slightly exceeds persistence in two of the three scenarios. This is a meaningful improvement over the 400‑patient runs, where the neural model was far behind. However, the signal remains weak, the differences are small, and none of the models demonstrate a clear, consistent advantage over the trivial “stay‑where‑you‑are” rule. I do not describe this as a successful predictive model or clinical evidence.

The evaluation script also measures performance specifically on changed-stage windows and records paired patient-level bootstrap intervals for the accuracy difference from persistence. Those intervals are simulation diagnostics for this experiment; they are not clinical confidence intervals. The full per-run CSVs created by the CI job are temporary CI outputs and are not committed to this repository. You can reproduce the analysis locally using the command below.

Results can change with the data-generating assumptions, sample size, random seeds, dependency versions, and training settings. I do not present these synthetic results as clinical performance.

## Run the project locally

I recommend Python 3.12, which is the version recorded in the repository's .python-version file.

1. Clone the repository and enter the project directory:

    git clone https://github.com/sanafirdouse2323-glitch/Multimodal-Disease-Progression-Lab.git
    cd Multimodal-Disease-Progression-Lab

2. Create and activate a virtual environment.

   Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

   macOS or Linux:

    python -m venv .venv
    source .venv/bin/activate

3. Install the dependencies and launch the dashboard:

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    streamlit run app.py

4. Open the local address printed by Streamlit in your browser.

The requirements file installs CPU-only PyTorch. A GPU is not required for this demonstration.

## Run the tests and experiments

From the repository root, run the automated tests:

Windows PowerShell:

    $env:PYTHONPATH = "src"
    python -m pytest -q

macOS or Linux:

    PYTHONPATH=src python -m pytest -q

Run one reproducible synthetic experiment:

    python scripts/run_experiment.py --patients 120 --epochs 3 --seed 42 --scenario progression_signal --output smoke-summary.json

Run the validation workflow on a prepared CSV:

    python scripts/run_external_validation.py --input my_data.csv --output validation-summary.json

Choose any of the three supported scenario names:

    python scripts/run_experiment.py --patients 120 --epochs 3 --seed 42 --scenario no_signal
    python scripts/run_experiment.py --patients 120 --epochs 3 --seed 42 --scenario difficult

Run the repeated-seed evaluation across all three scenarios:

    python scripts/evaluate_progression_scenarios.py --patients 400 --seeds 10 --epochs 5 --bootstrap-replicates 500 --runs-output progression_scenario_runs.csv --summary-output progression_scenario_summary.csv

The repeated-seed script writes one CSV with per-run results and another with aggregated scenario summaries. It compares Random Forest, Logistic Regression, and neural fusion against persistence, includes modality ablations, records changed-stage metrics, and calculates paired patient-level bootstrap intervals for accuracy differences. These CSV files are generated outputs; I do not treat them as source files, and I do not commit them unless there is a specific reason to preserve a result.

## Use a spreadsheet of my own data

The homepage offers three choices in the centre of the page:

- **Synthetic demo:** runs the built-in artificial example. No file is needed.
- **Enter simple numbers:** lets a visitor edit a compact table with a person number and three stage labels. The blank number sheet uses the same format and can be uploaded again.
- **Upload CSV:** accepts either the simple four-column number sheet or a detailed longitudinal CSV.

For a detailed CSV, the required columns are **patient_id**, **time_months**, and **current_stage**. Optional columns are **age_years**, **sex_binary**, **lab_a**, **lab_b**, **img_0** through **img_7**, and **wear_0** through **wear_5**.

The detailed CSV path accepts numerical features that have already been extracted. It does not read image files or process raw wearable sensor streams. The complete schema, validation rules, and upload instructions are in [UPLOAD_DATA_GUIDE.md](UPLOAD_DATA_GUIDE.md).

The public hosted application receives any file uploaded to it. Do not upload identifiable or confidential health information. For sensitive or regulated research data, use an institutionally approved secure environment and follow the relevant consent, ethics, and data-governance requirements.

A CSV passing format validation only means that it meets the checks implemented by this prototype. It does not establish that the dataset is clinically meaningful, representative, unbiased, legally usable, or suitable for drawing a research conclusion.

## Important methodological limitations

- The next visit may occur after different time intervals; the task is not a fixed-horizon forecast.
- The generated stage labels and relationships are artificial and have no inherent medical interpretation.
- A feature-level CSV upload is not raw-image or raw-sensor analysis.
- The models may not outperform the persistence baseline. The current repeated-seed results show that they do not do so on mean overall accuracy.
- The additional missing-modality test masks modalities at evaluation time after training on the original training split. It does not prove robustness to real-world missing-not-at-random data.
- The causal-effect tab uses its own synthetic dataset and known effect. It does not estimate a causal effect from an uploaded progression CSV.
- The subgroup results are descriptive. They do not establish fairness, and the optional numeric group code is not interpreted as a particular identity or category by the software.
- The prototype has not been clinically validated, externally validated, or approved for patient care.

I describe the implementation details and limitations in [METHODS_AND_LIMITATIONS.md](METHODS_AND_LIMITATIONS.md).

## Repository structure

| Path | Purpose |
|---|---|
| app.py | Thin Streamlit entrypoint that loads `src/medprogress/ui.py`. |
| src/medprogress/ui.py | Streamlit input controls, data-source selection, and experiment runner. |
| src/medprogress/ui_results.py | Streamlit result tabs, transition metrics, charts, and CSV/JSON exports. |
| src/medprogress/data.py | Synthetic data generation (interval-scaled hazards), CSV validation, 26-feature causal longitudinal example construction, and participant-level splitting. |
| src/medprogress/evaluation.py | Classical models (RF, LR, HistGradientBoosting), longitudinal GRU fusion (`LongitudinalFusionNet`), modality gating, transition metrics, MCAR/MAR stress testing, and subgroup summaries. |
| src/medprogress/causal.py | Separate synthetic treatment-effect simulation with known ground truth. |
| src/medprogress/experiment.py | End-to-end experiment orchestration. |
| src/medprogress/simple_input.py | Integer-only number table for visitors who do not have a detailed CSV. |
| scripts/run_experiment.py | Command-line runner for one synthetic experiment. |
| scripts/run_external_validation.py | Command-line validator and evaluator for a prepared longitudinal CSV. |
| scripts/evaluate_progression_scenarios.py | Repeated-seed, multi-scenario comparison and bootstrap diagnostics. |
| tests/ | Regression tests for the app, data handling, models, causal simulation, uploads, and synthetic scenarios. |
| .github/workflows/tests.yml | GitHub Actions tests, smoke experiment, and repeated-seed evaluation. |
| examples/sample_run_summary.json | Historical synthetic output recorded before the three-scenario generator was introduced. |
| templates/longitudinal_upload_template.csv | Blank longitudinal CSV template. |
| UPLOAD_DATA_GUIDE.md | Detailed CSV schema, validation and privacy instructions. |
| METHODS_AND_LIMITATIONS.md | Explanation of the workflow, model design, evaluation, and scientific boundaries. |
| GITHUB_SETUP.md | Local setup and GitHub contribution instructions. |
| DEPLOYMENT.md | Render deployment configuration and verification steps. |

## How I maintain the project

I use GitHub Actions to run the tests and synthetic experiments on pull requests and pushes to main. My Render service is connected to the main branch with automatic deployment enabled. A successful GitHub merge does not, by itself, prove that the website has deployed successfully; I check the Render deployment record and confirm the deployed commit before describing a revision as live.

For maintenance instructions, see [GITHUB_SETUP.md](GITHUB_SETUP.md) and [DEPLOYMENT.md](DEPLOYMENT.md).

---

I built this repository as a transparent, reproducible educational prototype. I welcome careful inspection of its code and results, especially where the evidence shows that the current models still need improvement.

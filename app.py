from pathlib import Path
import sys
import importlib.util

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location("medprogress_ui", ROOT / "src" / "medprogress" / "ui.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
# DATA_AND_RESULTS_GUIDE.md
# Full guide: data fields, processing, models, and result meanings
# synthetic_preview_rows
# make_synthetic_cohort(n_patients=30, seed=42, scenario=scenario)
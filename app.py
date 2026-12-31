from pathlib import Path
import sys
import importlib.util

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location("medprogress_ui", ROOT / "src" / "medprogress" / "ui.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
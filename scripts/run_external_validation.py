from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from medprogress.data import prepare_uploaded_cohort, read_uploaded_csv
from medprogress.experiment import run_experiment
from medprogress.simple_input import simple_table_to_cohort


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and evaluate an uploaded longitudinal CSV.")
    parser.add_argument("--input", type=Path, required=True, help="Path to a longitudinal CSV.")
    parser.add_argument("--output", type=Path, default=Path("external_validation_summary.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    raw = read_uploaded_csv(args.input.read_bytes())
    is_simple = all(column in raw.columns for column in ("Person number", "Month 0 stage", "Month 6 stage", "Month 12 stage"))
    cohort = simple_table_to_cohort(raw) if is_simple else prepare_uploaded_cohort(raw)

    result = run_experiment(
        seed=args.seed,
        epochs=args.epochs,
        cohort=cohort,
        simple_numbers=is_simple,
    )

    summary = {
        "data_mode": result["data_mode"],
        "patients": int(result["cohort"]["patient_id"].nunique()),
        "visit_windows": int(len(result["examples"])),
        "test_windows": int(len(result["splits"].test)),
        "benchmarks": result["benchmarks"].to_dict(orient="records"),
        "neural_metrics": result["neural_metrics"],
        "causal_simulation": result["causal"],
        "disclaimer": "External validation on supplied data; not clinical evidence.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"Wrote external validation summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""rb00_preflight_gate.py: Preflight & Environment Sanity Gate for Route B v2 (Paper 1.0 / 09_tbi_aki).

Checks:
  1. Strict isolation from Paper 2.0 (10_serial_ct_conformal_triage)
  2. Raw database readability for JinhuaNSICU v1.2, MIMIC-IV v3.1, and eICU-CRD v2.0
  3. Non-destructive output directory results/route_b_v2 (preserves legacy results/jinhu & _submission_IJMI)
  4. Disk space >= 10 GB on E:
  5. Writes scripts/.gate_passed via gate.pass_gate()
"""
import os
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
SCRIPTS = SCRIPT_DIR
OUT_V2 = ROOT / "results" / "route_b_v2"
sys.path.insert(0, str(SCRIPTS))
import gate  # noqa: E402

JH_DIR = Path(os.environ.get("JINHUA_RAW_DIR", "F:/JinhuaNSICU/JinhuaNSICU_db_extracted/JinhuaNSICU_db/data"))
M4_DIR = Path(os.environ.get("MIMIC4_RAW_DIR", "E:/TBI subtype/data/mimic-iv-3.1"))
EICU_DIR = Path(os.environ.get("EICU_RAW_DIR", "E:/TBI subtype/data/eicu-crd-2.0"))


def main():
    # 1. Verify isolation & paths
    assert "10_serial_ct" not in str(ROOT), "FATAL: Paper 2.0 path contamination!"
    raw_checks = {
        "Jinhua_orders": JH_DIR / "orders.csv",
        "Jinhua_labs": JH_DIR / "laboratory_test.csv",
        "Jinhua_meds": JH_DIR / "medication.csv",
        "Jinhua_vitals": JH_DIR / "vital_signs.csv",
        "Jinhua_mr": JH_DIR / "medical_record.csv",
        "MIMIC_icustays": M4_DIR / "icu/icustays.csv.gz",
        "MIMIC_chartevents": M4_DIR / "icu/chartevents.csv.gz",
        "MIMIC_labevents": M4_DIR / "hosp/labevents.csv.gz",
        "eICU_patient": EICU_DIR / "patient.csv.gz",
        "eICU_lab": EICU_DIR / "lab.csv.gz",
    }
    for name, p in raw_checks.items():
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Preflight FAIL: missing or empty {name} -> {p}")
        print(f"  [OK] {name}: {p.stat().st_size / 1e6:.2f} MB")

    # 2. Disk free space check
    free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    print(f"  [OK] Project root free disk space: {free_gb:.2f} GB")
    assert free_gb >= 10.0, f"Insufficient disk space at {ROOT} ({free_gb:.2f} GB < 10 GB)"

    # 3. Create isolated Route B v2 output directories
    for sub in ["", "models", "preds", "tables", "figures", "audit"]:
        (OUT_V2 / sub).mkdir(parents=True, exist_ok=True)
    print(f"  [OK] Isolated v2 output directory ready: {OUT_V2}")

    # 4. Pass gate
    gate.pass_gate(str(SCRIPTS))


if __name__ == "__main__":
    main()

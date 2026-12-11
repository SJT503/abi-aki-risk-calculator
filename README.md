# Transnational Rolling Acute Kidney Injury Surveillance After Acute Brain Injury (Route B v2)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![TRIPOD+AI](https://img.shields.io/badge/Reporting-TRIPOD%2BAI-teal.svg)](https://www.bmj.com/content/385/bmj-2023-078378)

Open-source extraction, feature engineering, frozen LightGBM ensemble weights (`236` routine EHR features), multiplicity-scaled prior-anchored local silent-mode hospital recalibration scripts, and bilingual interactive risk calculator (`calculator_p2/`) accompanying:

> **Missingness-Routed Dynamic Kidney Injury Surveillance and Silent-Mode Recalibration Across Transnational Neurocritical Care**  
> **Authors:** Jiangtao Sheng¹*, Xueer Liu¹, Runmin Lin¹, Qiaochu Sun¹, Xiaoxuan Chen¹, Kangsheng Li¹, Weiqiang Chen²*  
> **Affiliations:**  
> ¹ Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China  
> ² Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College, Shantou, Guangdong, China  
> **Corresponding Authors:** Jiangtao Sheng, PhD (`jtsheng@stu.edu.cn`) & Weiqiang Chen, MD (`wqchen@stu.edu.cn`)  
> **Funding:** The authors received no specific funding for this work.

---

## 1. Architecture & Three-Cohort Overview (`24,193` ICU Stays | `22,182` Unique Patients | `269,000` Strictly Pre-Onset 6-h Checkpoints)

| Cohort | Country & Setting | Eligible Stays (Unique Patients) | Strictly Pre-Onset 6-h Checkpoints | Any AKI (`>=Stage 1` or RRT, 48 h) | Severe AKI (`Stage 3` or RRT, 48 h) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **JinhuaNSICU v1.2 (Dev 80%)** | China Neurosurgical ICU (`OMIX011033`) | `3,503` (`3,388`) | `52,293` | `454` stays (`2,247` ckpt) | `60` stays (`245` ckpt) |
| **JinhuaNSICU v1.2 (Holdout 20%)** | China Patient-Grouped Holdout (`0` overlap) | `879` (`848`) | `13,197` | `102` stays (`525` ckpt) | `11` stays (`44` ckpt) |
| **MIMIC-IV v3.1 (External)** | US Academic Tertiary Center (2008–2022, strict `hadm_id` ICD-9/10) | `9,879` (`8,807`) | `108,297` | `1,914` stays (`8,730` ckpt) | `175` stays (`572` ckpt) |
| **eICU-CRD v2.0 (External)** | US Multi-Center Network (`173` Hospitals) | `9,932` (`9,139`) | `95,213` | `1,164` stays (`5,510` ckpt) | `145` stays (`514` ckpt) |

- **100% Direct Raw Database Extraction & Zero Legacy Cache Dependency**: `rb01a..rb03b` extract directly from raw JinhuaNSICU v1.2 CSVs, MIMIC-IV v3.1 `.csv.gz` (strictly index-admission `hadm_id` matched across ICD-9 and ICD-10 with full dual Quan Charlson), and eICU-CRD v2.0 `.csv.gz` (configurable via `ABI_AKI_PROJECT_ROOT`, `JINHUA_RAW_DIR`, `MIMIC4_RAW_DIR`, and `EICU_RAW_DIR`).
- **Zero hourly urine-output or bedside GCS dependency**: Operates exclusively on `236` routine laboratory, vital-sign, blood-gas, and neuro-therapy features selected via 5-fold patient-grouped cross-validation (`99.0%` cumulative gain from `377` harmonized, timestamp-deduplicated candidates across `23` laboratory and `6` vital-sign families).
- **Strictly pre-onset surveillance (`0%` post-onset checkpoints)**: Every evaluation grid is truncated strictly prior to the earliest KDIGO 2012 Stage 1 (`>=1.5x` baseline or `>=0.3 mg/dL` within 48 h) or RRT timestamp (`t < onset_hr`), passing dual-branch zero-circularity and 29-variable physical unit assertion gates.
- **Native missingness routing**: Unmeasured laboratory slots remain native `NaN`s routed by learned split directions rather than cross-cohort median imputation (which collapses externally from `0.776` in China to `0.596` in MIMIC-IV and `0.559` in eICU-CRD).

---

## 2. Locked Empirical Results (1,000-Resample Unique-Patient Cluster Bootstrap)

- **Severity-Resolved Discrimination (`(t, t + 48 h]`)**:
  - **Tier 1 — Any AKI (`>=Stage 1` or RRT)**: Jinhua Holdout `0.804 (0.753–0.850)`, MIMIC-IV `0.701 (0.687–0.715)`, eICU-CRD `0.706 (0.687–0.723)`.
  - **Intermediate — Stage `>=2` AKI**: Jinhua Holdout `0.878 (0.794–0.940)`, MIMIC-IV `0.804 (0.766–0.841)`, eICU-CRD `0.772 (0.728–0.809)`.
  - **Tier 2 — Severe AKI (`Stage 3` or RRT)**: Jinhua 5-fold Dev CV `0.929` / Holdout `0.793 (0.645–0.945; 36.2x AUPRC lift)`, MIMIC-IV **`0.844 (0.796–0.885; 48.5x AUPRC lift)`**, eICU-CRD **`0.812 (0.765–0.856; 25.2x AUPRC lift)`**.
- **Complete Creatinine-Free Domain Ablation (`0` creatinine features; `221` non-creatinine predictors retained)**:
  - Severe AKI AUROC remains **`0.830`** (Jinhua Holdout), **`0.821`** (MIMIC-IV), and **`0.790`** (eICU-CRD).
- **Within-Hospital Silent-Mode Prior-Anchored Updating (`57` US eICU Hospitals with `>=20` pos ckpt)**:
  - Domestic US inter-hospital Any-AKI AUROC IQR is `0.100 (0.664–0.764; median 0.721)`, wider than the `0.098` China-to-US difference.
  - Evaluated strictly on untouched 50%-patient holdout folds without cross-fold concatenation, multiplicity-scaled silent-mode prior-anchored updating reduces median within-hospital `|calibration-in-the-large|` by `10.1%` from `0.441` to **`0.397`** across all `57` evaluable centers (Brier improved in `56.1%`), and by **`34.8%`** (`0.287` to **`0.187`**; Brier improved in `61.9%`) across `21` centers with `>=20` event stays, without external data sharing or tree refitting.
- **Pre-Onset Clinical Warning (`@0.15` Tier 1 working threshold) & Mortality Gradient**:
  - Pre-onset median warning lead time: `16.3 h` (Jinhua, `NNE = 3.27`), `20.6 h` (MIMIC-IV, `NNE = 2.46`), and `20.4 h` (eICU-CRD, `NNE = 2.90`).
  - Stay-level peak risk `Q1 -> Q4` hospital mortality rises `0.45% -> 18.18% (40.4x)` in Jinhua, `2.96% -> 32.75% (11.1x)` in MIMIC-IV, and `2.94% -> 29.40% (10.0x)` in eICU-CRD.

---

## 3. Repository Layout & Reproducible Pipeline

- **`analysis/`** — Complete, self-contained Route B v2 pipeline scripts (`gate.py` + `quan_charlson.py` included; override raw data paths via `ABI_AKI_PROJECT_ROOT`, `JINHUA_RAW_DIR`, `MIMIC4_RAW_DIR`, `EICU_RAW_DIR`):
  1. `analysis/rb00_preflight_gate.py` — Environment and raw database preflight gate.
  2. `analysis/rb01a_jinhua_v2_extract.py` & `analysis/rb01b_jinhua_v2_grid_features.py` — JinhuaNSICU v1.2 (`OMIX011033`) episode reconstruction, timestamp deduplication, 29-variable physical unit assertion gate, and strictly pre-onset 6-h causal feature matrix.
  3. `analysis/rb02a_m4_v2_extract.py` & `analysis/rb02b_m4_v2_grid_features.py` — MIMIC-IV v3.1 direct `hadm_id` ICD-9/10 cohort, dual Quan Charlson, 23-lab & 6-vital extraction, deduplication, unit gate, and 6-h causal feature matrix.
  4. `analysis/rb03a_eicu_v2_extract.py` & `analysis/rb03b_eicu_v2_grid_features.py` — eICU-CRD v2.0 direct multi-center cohort, dual Quan Charlson, 23-lab & 6-vital extraction, deduplication, unit gate, and 6-h causal feature matrix.
  5. `analysis/rb04a_model_dev_and_transfer.py` — Patient-grouped 80/20 split (`seed=42`, `0` overlap), 5-fold CV feature selection (`236` features), frozen LightGBM training (`model_objects/frozen_models_v2.pkl`), 5-architecture tournament, 1,000-patient cluster bootstrap, and TreeSHAP.
  6. `analysis/rb04b_clinical_ablation_and_subgroups.py` — Complete creatinine-free domain ablation, per-fold untouched holdout silent-mode recalibration hierarchy & warmup ladder, pre-onset action ladder, 3-cohort mortality/LOS stratification, osmotherapy + 24-h CKD-free landmark sensitivity, temporal Mann-Kendall tests, 12-stratum subgroups, and `numbers_ledger_v2.csv`.
  7. `analysis/rb05a_main_figs12_v2.py` & `analysis/rb05b_main_figs34_supp_v2.py` — 600-DPI publication figures (`Fig1`–`Fig4`, `SuppFig1`–`SuppFig3`).
  8. `analysis/rb06a_build_manuscript_md_v2.py`, `analysis/rb06b_build_docx_packages_v2.py`, & `analysis/rb07_sync_opensource_repo_v2.py` — JSON-bound manuscript and open-source artifact builders.
- **`calculator_p2/`** — Interactive bilingual (English / 中文) Streamlit rolling risk calculator (`streamlit run calculator_p2/app.py`; self-test: `pytest -q calculator_p2/tests/`).

---

## 4. Data Access, Ethics, Funding & Disclaimer

- **Databases**: JinhuaNSICU v1.2 (`OMIX011033`, https://ngdc.cncb.ac.cn/omix/release/OMIX011033), MIMIC-IV v3.1 (https://physionet.org/content/mimiciv/3.1/), and eICU-CRD v2.0 (https://physionet.org/content/eicu-crd/2.0/); no individual patient records are distributed in this repository.
- **Funding**: The authors received no specific funding for this work.
- **Competing Interests**: The authors declare no competing interests.
- **Clinical Disclaimer**: Designed for clinical decision support research; institutions must perform local silent-mode warmup evaluation, verify local laboratory units, and confirm alert thresholds prior to clinical use. Provided under the MIT License without warranty.

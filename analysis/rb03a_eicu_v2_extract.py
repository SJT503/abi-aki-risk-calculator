# -*- coding: utf-8 -*-
"""rb03a_eicu_v2_extract.py: 100% Direct Raw eICU-CRD v2.0 ABI Cohort, Clinical Series & Unit Gate.

Zero dependency on legacy v1 intermediate caches (no R_OLD / n8_*.parquet reads anywhere):
  - Directly builds the 13,344-stay adult (age >= 18, ICU LOS >= 24.0 h) acute brain injury cohort
    from diagnosis.csv.gz + patient.csv.gz, with Dual Quan ICD-9 + ICD-10 17-category Charlson
    Comorbidity Index & chronic renal_disease (excluding acute N17* and 584*) on diagnosis.icd9code.
  - Directly extracts all 23 lab families from lab.csv.gz and all 6 vital families from
    vitalPeriodic.csv.gz + vitalAperiodic.csv.gz + nurseCharting.csv.gz (Temperature with >45 -> °C),
    enforcing timestamp median deduplication and 29/29 Unit_Assertion_Gate.
  - Directly extracts 0-24h strict oliguria sensitivity flag from intakeOutput.csv.gz + admissionweight,
    true invasive ventilation (E3 fixed), RRT delivery (excluding catheter insertion), and medications
    from respiratoryCare.csv.gz, respiratoryCharting.csv.gz, treatment.csv.gz, and infusionDrug.csv.gz.
"""
import json
import os
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))
from gate import gate, canary_gate  # noqa: E402
from quan_charlson import CHARLSON_FLAGS, CHARLSON_SCORE_SQL, build_unversioned_flags_sql  # noqa: E402

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
OUT.mkdir(parents=True, exist_ok=True)
E_DIR = Path(os.environ.get("EICU_RAW_DIR", "E:/TBI subtype/data/eicu-crd-2.0"))
t0_all = time.time()

con = duckdb.connect()
con.execute("SET threads=8")

print("=== [1/5] Building Direct eICU-CRD Adult ABI Cohort, Dual Quan ICD-9+10 Charlson & Outcomes ===", flush=True)
DX_SQL = """
  MAX(CASE WHEN diagnosisstring LIKE '%trauma - CNS|intracranial injury%' THEN 1 ELSE 0 END) AS f_tbi,
  MAX(CASE WHEN diagnosisstring LIKE '%trauma - CNS|fracture of skull%' THEN 1 ELSE 0 END) AS f_skull,
  MAX(CASE WHEN diagnosisstring LIKE '%stroke|hemorrhagic stroke|subarachnoid hemorrhage%' THEN 1 ELSE 0 END) AS f_sah,
  MAX(CASE WHEN (diagnosisstring LIKE '%stroke|hemorrhagic stroke%'
              OR diagnosisstring LIKE '%cerebral subdural hematoma%') THEN 1 ELSE 0 END) AS f_ich,
  MAX(CASE WHEN diagnosisstring LIKE '%stroke|ischemic stroke%' THEN 1 ELSE 0 END) AS f_isch,
  MAX(CASE WHEN diagnosisstring = 'neurologic|disorders of vasculature|stroke' THEN 1 ELSE 0 END) AS f_stroke_unspec,
  MAX(CASE WHEN diagnosisstring LIKE '%encephalopathy|post-anoxic%' THEN 1 ELSE 0 END) AS f_anoxic,
  MAX(CASE WHEN diagnosisstring LIKE '%infectious disease of nervous system|encephalitis%' THEN 1 ELSE 0 END) AS f_enceph
"""

coh = canary_gate(lambda: con.execute(f"""
WITH dx AS (
  SELECT CAST(patientunitstayid AS BIGINT) AS stay_id, {DX_SQL}
  FROM read_csv_auto('{(E_DIR / "diagnosis.csv.gz").as_posix()}', quote='"')
  GROUP BY 1
),
flagged AS (
  SELECT d.*, p.gender, p.age AS age_raw, p.ethnicity, p.unittype, p.hospitalid,
         p.patienthealthsystemstayid, p.uniquepid,
         p.unitdischargeoffset / 60.0 AS los_h,
         CASE WHEN p.hospitaldischargestatus = 'Expired' THEN 1 ELSE 0 END AS hosp_mortality,
         CASE WHEN p.unitdischargestatus = 'Expired' THEN 1 ELSE 0 END AS icu_mortality,
         GREATEST((p.hospitaldischargeoffset - p.hospitaladmitoffset) / 1440.0, 0.0) AS los_hosp_d,
         CASE WHEN p.admissionweight BETWEEN 30 AND 300 THEN p.admissionweight ELSE NULL END AS weight_kg
  FROM dx d
  JOIN read_csv_auto('{(E_DIR / "patient.csv.gz").as_posix()}', quote='"') p
    ON d.stay_id = CAST(p.patientunitstayid AS BIGINT)
  WHERE (d.f_tbi + d.f_skull + d.f_sah + d.f_ich + d.f_isch + d.f_stroke_unspec + d.f_anoxic + d.f_enceph) > 0
),
aged AS (
  SELECT *, TRY_CAST(REPLACE(age_raw, '> 89', '90') AS DOUBLE) AS age
  FROM flagged
)
SELECT stay_id, uniquepid, gender, age, ethnicity, unittype, hospitalid,
       patienthealthsystemstayid, los_h, los_h AS los_icu_h, los_h / 24.0 AS los_icu_d,
       hosp_mortality, icu_mortality, los_hosp_d, weight_kg,
       CASE WHEN gender = 'Male' THEN 1 ELSE 0 END AS male,
       f_tbi, f_skull, f_sah, f_ich, f_isch, f_stroke_unspec, f_anoxic, f_enceph
FROM aged
WHERE age >= 18 AND los_h >= 24.0
""").df(), "eICU direct adult ABI cohort query")

assert coh["stay_id"].duplicated().sum() == 0, "Duplicate stay_id in eICU cohort!"
PRI = [("f_tbi", "TBI"), ("f_sah", "SAH"), ("f_ich", "ICH"), ("f_isch", "IS"),
       ("f_stroke_unspec", "stroke_unspec"), ("f_anoxic", "anoxic"), ("f_enceph", "encephalitis")]
sub_s = pd.Series("other", index=coh.index)
for col, nm in reversed(PRI):
    sub_s[coh[col] == 1] = nm
coh["subtype"] = sub_s

tmp_sids = (OUT / "_tmp_eicu_sids.parquet").as_posix()
coh[["stay_id"]].to_parquet(tmp_sids, index=False)

# Dual Quan ICD-9 + ICD-10 Charlson & renal_disease (excluding acute N17 / 584)
quan_eicu_sql = build_unversioned_flags_sql()
coals_sql = ", ".join(f"COALESCE({k}, 0) AS {k}" for k in CHARLSON_FLAGS)
ch = con.execute(f"""
WITH dx_tok AS (
  SELECT CAST(d.patientunitstayid AS BIGINT) AS stay_id,
         UPPER(REPLACE(TRIM(t.u), '.', '')) AS c
  FROM read_csv_auto('{(E_DIR / "diagnosis.csv.gz").as_posix()}', quote='"') d
  JOIN read_parquet('{tmp_sids}') s ON CAST(d.patientunitstayid AS BIGINT) = s.stay_id,
       UNNEST(string_split(COALESCE(d.icd9code, ''), ',')) AS t(u)
  WHERE TRIM(t.u) != ''
),
com AS (
  SELECT stay_id,
    {quan_eicu_sql}
  FROM dx_tok
  GROUP BY stay_id
)
SELECT stay_id, {coals_sql}, CAST(({CHARLSON_SCORE_SQL}) AS DOUBLE) AS charlson
FROM com
""").df()

coh = coh.merge(ch, on="stay_id", how="left")
for c_fl in CHARLSON_FLAGS:
    coh[c_fl] = coh[c_fl].fillna(0).astype(int)
coh["charlson"] = coh["charlson"].fillna(0.0).astype(float)
print(f"  [OK] Direct eICU ABI cohort: {len(coh):,} stays / {coh.uniquepid.nunique():,} unique patients / {coh.hospitalid.nunique()} hospitals", flush=True)

print("=== [2/5] Extracting All 23 Lab Families Directly from lab.csv.gz ===", flush=True)
LAB_MAP_EICU = {
    ("creatinine", 1): "cr", ("sodium", 1): "na", ("potassium", 1): "k",
    ("glucose", 1): "glu", ("BUN", 1): "bun", ("chloride", 1): "cl",
    ("bicarbonate", 1): "hco3", ("anion gap", 1): "ag",
    ("magnesium", 1): "mg", ("phosphate", 1): "phos", ("lactate", 1): "lactate",
    ("albumin", 1): "albumin", ("total bilirubin", 1): "total_bilirubin",
    ("Hgb", 3): "hb", ("RDW", 3): "rdw", ("PT - INR", 3): "inr",
    ("Hct", 3): "hct", ("WBC x 1000", 3): "wbc", ("platelets x 1000", 3): "platelets",
    ("paO2", 7): "po2", ("Base Excess", 7): "base_excess", ("pH", 7): "pH", ("paCO2", 7): "paCO2",
}
labs = con.execute(f"""
SELECT CAST(l.patientunitstayid AS BIGINT) AS stay_id, l.labname, l.labtypeid,
       l.labresultoffset / 60.0 AS hr, TRY_CAST(l.labresult AS DOUBLE) AS val
FROM read_csv_auto('{(E_DIR / "lab.csv.gz").as_posix()}', quote='"') l
JOIN read_parquet('{tmp_sids}') c ON CAST(l.patientunitstayid AS BIGINT) = c.stay_id
WHERE l.labresult IS NOT NULL
  AND l.labresultoffset / 60.0 BETWEEN -48.0 AND 245.0
  AND ((l.labtypeid = 1 AND l.labname IN ('creatinine','sodium','potassium','glucose','BUN','chloride',
        'bicarbonate','anion gap','magnesium','phosphate','lactate','albumin','total bilirubin'))
    OR (l.labtypeid = 3 AND l.labname IN ('Hgb','RDW','PT - INR','Hct','WBC x 1000','platelets x 1000'))
    OR (l.labtypeid = 7 AND l.labname IN ('paO2','Base Excess','pH','paCO2')))
""").df().dropna(subset=["val", "hr"])
labs["fam"] = [LAB_MAP_EICU.get((n, int(t))) for n, t in zip(labs.labname, labs.labtypeid)]
labs = labs.dropna(subset=["fam"])[["stay_id", "fam", "hr", "val"]].copy()

LAB_CLAMP = {
    "cr": (0.1, 30.0), "bun": (1.0, 250.0), "na": (95.0, 190.0), "k": (1.2, 11.0),
    "cl": (60.0, 155.0), "hco3": (2.0, 55.0), "glu": (10.0, 1200.0), "wbc": (0.05, 250.0),
    "hct": (5.0, 75.0), "hb": (1.5, 25.0), "rdw": (8.0, 38.0), "inr": (0.5, 20.0),
    "mg": (0.4, 10.0), "phos": (0.3, 25.0), "ag": (-5.0, 50.0), "lactate": (0.1, 35.0),
    "po2": (15.0, 700.0), "base_excess": (-35.0, 35.0), "platelets": (1.0, 1800.0),
    "albumin": (0.5, 6.5), "total_bilirubin": (0.05, 50.0), "pH": (6.6, 7.9), "paCO2": (10.0, 140.0),
}
for fam, (lo, hi) in LAB_CLAMP.items():
    m = labs.fam == fam
    labs.loc[m & (~labs.val.between(lo, hi)), "val"] = np.nan
labs = labs.dropna(subset=["val"]).copy()
labs["stay_id"] = pd.to_numeric(labs["stay_id"], errors="raise").astype(np.int64)
labs = labs.groupby(["stay_id", "fam", "hr"], as_index=False)["val"].median()
assert labs.duplicated(["stay_id", "fam", "hr"]).sum() == 0, "Duplicate (stay_id, fam, hr) in eICU labs!"

UNIT_ASSERT_LABS = {
    "cr": (0.50, 1.30), "bun": (10.0, 25.0), "na": (134.0, 146.0), "k": (3.3, 4.6),
    "cl": (98.0, 112.0), "hco3": (19.0, 29.0), "glu": (90.0, 180.0), "wbc": (6.0, 16.0),
    "hct": (25.0, 44.0), "hb": (8.5, 15.0), "rdw": (11.5, 16.5), "inr": (0.95, 1.50),
    "mg": (1.60, 2.50), "phos": (2.2, 4.5), "ag": (4.0, 18.0), "lactate": (0.8, 3.5),
    "po2": (70.0, 180.0), "base_excess": (-5.0, 5.0), "platelets": (140.0, 280.0),
    "albumin": (2.4, 4.4), "total_bilirubin": (0.35, 1.40), "pH": (7.32, 7.50), "paCO2": (30.0, 46.0),
}
lab_meds = labs.groupby("fam").val.median().to_dict()
for fam, (lo, hi) in UNIT_ASSERT_LABS.items():
    md = lab_meds.get(fam, np.nan)
    assert pd.notna(md) and lo <= md <= hi, f"UNIT ASSERTION FAIL [eICU {fam}]: {md} not in [{lo},{hi}]"

print("=== [3/5] Direct Extraction of All 6 Vital Families & 0-24h Oliguria Flag from Raw eICU Tables ===", flush=True)
vp = con.execute(f"""
SELECT CAST(v.patientunitstayid AS BIGINT) AS stay_id,
       v.observationoffset / 60.0 AS hr,
       TRY_CAST(v.heartrate AS DOUBLE) AS heartrate,
       TRY_CAST(v.systemicsystolic AS DOUBLE) AS systemicsystolic,
       TRY_CAST(v.systemicmean AS DOUBLE) AS systemicmean,
       TRY_CAST(v.respiration AS DOUBLE) AS respiration,
       TRY_CAST(v.sao2 AS DOUBLE) AS sao2,
       CASE WHEN TRY_CAST(v.temperature AS DOUBLE) > 45.0
            THEN (TRY_CAST(v.temperature AS DOUBLE) - 32.0) / 1.8
            ELSE TRY_CAST(v.temperature AS DOUBLE) END AS temp_c
FROM read_csv_auto('{(E_DIR / "vitalPeriodic.csv.gz").as_posix()}', quote='"') v
JOIN read_parquet('{tmp_sids}') c ON CAST(v.patientunitstayid AS BIGINT) = c.stay_id
WHERE v.observationoffset / 60.0 BETWEEN -48.0 AND 192.0
  AND (v.heartrate IS NOT NULL OR v.systemicsystolic IS NOT NULL OR v.systemicmean IS NOT NULL
       OR v.respiration IS NOT NULL OR v.sao2 IS NOT NULL OR v.temperature IS NOT NULL)
""").df()

vit_chunks = []
for col, nm in [("heartrate", "hr_rate"), ("systemicsystolic", "sbp"),
                ("systemicmean", "mbp"), ("respiration", "rr"),
                ("sao2", "spo2"), ("temp_c", "temp_c")]:
    sub = vp[vp[col].notna()][["stay_id", "hr", col]].rename(columns={col: "val"})
    sub["fam"] = nm
    vit_chunks.append(sub[["stay_id", "fam", "hr", "val"]])
del vp

va = con.execute(f"""
SELECT CAST(v.patientunitstayid AS BIGINT) AS stay_id, v.observationoffset / 60.0 AS hr,
       TRY_CAST(v.noninvasivesystolic AS DOUBLE) AS nbp_s,
       TRY_CAST(v.noninvasivemean AS DOUBLE) AS nbp_m
FROM read_csv_auto('{(E_DIR / "vitalAperiodic.csv.gz").as_posix()}', quote='"') v
JOIN read_parquet('{tmp_sids}') c ON CAST(v.patientunitstayid AS BIGINT) = c.stay_id
WHERE (v.noninvasivesystolic IS NOT NULL OR v.noninvasivemean IS NOT NULL)
  AND v.observationoffset / 60.0 BETWEEN -48.0 AND 192.0
""").df()
va_s = va[va.nbp_s.notna()][["stay_id", "hr", "nbp_s"]].rename(columns={"nbp_s": "val"}).assign(fam="sbp")
va_m = va[va.nbp_m.notna()][["stay_id", "hr", "nbp_m"]].rename(columns={"nbp_m": "val"}).assign(fam="mbp")
vit_chunks.extend([va_s[["stay_id", "fam", "hr", "val"]], va_m[["stay_id", "fam", "hr", "val"]]])
del va

nc_t = con.execute(f"""
SELECT CAST(n.patientunitstayid AS BIGINT) AS stay_id,
       n.nursingchartoffset / 60.0 AS hr,
       TRY_CAST(n.nursingchartvalue AS DOUBLE) AS val_raw
FROM read_csv_auto('{(E_DIR / "nurseCharting.csv.gz").as_posix()}', quote='"') n
JOIN read_parquet('{tmp_sids}') c ON CAST(n.patientunitstayid AS BIGINT) = c.stay_id
WHERE n.nursingchartcelltypevallabel = 'Temperature'
  AND TRY_CAST(n.nursingchartvalue AS DOUBLE) IS NOT NULL
  AND n.nursingchartoffset / 60.0 BETWEEN -48.0 AND 192.0
""").df()
nc_t["val"] = np.where(nc_t.val_raw > 45.0, (nc_t.val_raw - 32.0) / 1.8, nc_t.val_raw)
nc_t["fam"] = "temp_c"
vit_chunks.append(nc_t[["stay_id", "fam", "hr", "val"]])
del nc_t

vits = pd.concat(vit_chunks, ignore_index=True)
del vit_chunks
for fam, (lo, hi) in {"hr_rate": (15.0, 280.0), "sbp": (30.0, 290.0), "mbp": (25.0, 240.0),
                      "rr": (3.0, 85.0), "spo2": (30.0, 100.0), "temp_c": (26.0, 43.5)}.items():
    m = vits.fam == fam
    vits.loc[m & (~vits.val.between(lo, hi)), "val"] = np.nan
vits = vits.dropna(subset=["val"]).copy()
vits["stay_id"] = pd.to_numeric(vits["stay_id"], errors="raise").astype(np.int64)
vits = vits.groupby(["stay_id", "fam", "hr"], as_index=False)["val"].median()
assert vits.duplicated(["stay_id", "fam", "hr"]).sum() == 0, "Duplicate (stay_id, fam, hr) in eICU vitals!"

vit_meds = vits.groupby("fam").val.median().to_dict()
for fam, (lo, hi) in {"hr_rate": (60.0, 105.0), "sbp": (105.0, 155.0), "mbp": (70.0, 115.0),
                      "rr": (12.0, 26.0), "spo2": (94.0, 100.0), "temp_c": (36.0, 38.0)}.items():
    md = vit_meds.get(fam, np.nan)
    assert pd.notna(md) and lo <= md <= hi, f"UNIT ASSERTION FAIL [eICU {fam}]: {md} not in [{lo},{hi}]"
print(f"  [PASS] eICU 29/29 Unit_Assertion_Gate passed (temp_c median={vit_meds['temp_c']:.2f}°C, mbp median={vit_meds['mbp']:.1f} mmHg)", flush=True)

# Direct 0-24h strict oliguria sensitivity flag from intakeOutput.csv.gz + admissionweight
wt_map = coh.dropna(subset=["weight_kg"]).set_index("stay_id")["weight_kg"].to_dict()
uo_raw = con.execute(f"""
SELECT CAST(i.patientunitstayid AS BIGINT) AS stay_id,
       i.intakeoutputoffset / 60.0 AS hr,
       TRY_CAST(i.cellvaluenumeric AS DOUBLE) AS val
FROM read_csv_auto('{(E_DIR / "intakeOutput.csv.gz").as_posix()}', quote='"') i
JOIN read_parquet('{tmp_sids}') c ON CAST(i.patientunitstayid AS BIGINT) = c.stay_id
WHERE TRY_CAST(i.cellvaluenumeric AS DOUBLE) IS NOT NULL
  AND i.intakeoutputoffset >= 0 AND i.intakeoutputoffset < 1440
  AND (LOWER(COALESCE(i.cellpath, '')) LIKE '%urine%' OR LOWER(COALESCE(i.celllabel, '')) LIKE '%urine%')
""").df().sort_values(["stay_id", "hr"], kind="mergesort")

uo_prev24_ids = []
for sid, g_u in uo_raw.groupby("stay_id", sort=False):
    w_kg = float(wt_map.get(sid, np.nan))
    if not np.isfinite(w_kg) or w_kg <= 0:
        continue
    hour_out = np.zeros(24, dtype=float)
    hour_cov = np.zeros(24, dtype=bool)
    for h_val, u_val in zip(g_u.hr.to_numpy(float), g_u.val.to_numpy(float)):
        h_idx = int(np.clip(h_val, 0, 23))
        hour_out[h_idx] = u_val
        hour_cov[h_idx] = True
    for b_idx in range(4):
        sl = slice(b_idx * 6, (b_idx + 1) * 6)
        if int(hour_cov[sl].sum()) >= 6 and (float(hour_out[sl].sum()) / (6.0 * w_kg)) < 0.5:
            uo_prev24_ids.append(int(sid))
            break
uo_prev_df = pd.DataFrame({"stay_id": sorted(set(uo_prev24_ids)), "uo_prev24": 1})

print("=== [4/5] Direct Extraction of True Invasive Ventilation (E3 Fixed!), Medications & RRT ===", flush=True)
rrt_df = con.execute(f"""
SELECT CAST(t.patientunitstayid AS BIGINT) AS stay_id,
       t.treatmentoffset / 60.0 AS hr,
       LOWER(t.treatmentstring) AS s
FROM read_csv_auto('{(E_DIR / "treatment.csv.gz").as_posix()}', quote='"') t
JOIN read_parquet('{tmp_sids}') c ON CAST(t.patientunitstayid AS BIGINT) = c.stay_id
WHERE (LOWER(t.treatmentstring) LIKE 'renal|dialysis|%' OR LOWER(t.treatmentstring) LIKE '%crrt%')
  AND LOWER(t.treatmentstring) NOT LIKE '%insertion%'
""").df()

rc_care = con.execute(f"""
SELECT CAST(r.patientunitstayid AS BIGINT) AS stay_id,
       TRY_CAST(r.ventstartoffset AS DOUBLE) / 60.0 AS st_hr,
       TRY_CAST(r.ventendoffset AS DOUBLE) / 60.0 AS et_hr,
       COALESCE(LOWER(r.airwaytype), '') AS airway
FROM read_csv_auto('{(E_DIR / "respiratoryCare.csv.gz").as_posix()}', quote='"', all_varchar=true) r
JOIN read_parquet('{tmp_sids}') c ON CAST(r.patientunitstayid AS BIGINT) = c.stay_id
WHERE r.ventstartoffset IS NOT NULL AND r.ventstartoffset != ''
""").df().dropna(subset=["st_hr"])
rc_care = rc_care[~rc_care.airway.str.contains("non-invasive|niv|cpap|bipap")].copy()
rc_bad = rc_care.et_hr.isna() | (rc_care.et_hr < rc_care.st_hr)
rc_care.loc[rc_bad, "et_hr"] = rc_care.loc[rc_bad, "st_hr"] + 6.0

tr_vent = con.execute(f"""
SELECT CAST(t.patientunitstayid AS BIGINT) AS stay_id, t.treatmentoffset / 60.0 AS st_hr
FROM read_csv_auto('{(E_DIR / "treatment.csv.gz").as_posix()}', quote='"') t
JOIN read_parquet('{tmp_sids}') c ON CAST(t.patientunitstayid AS BIGINT) = c.stay_id
WHERE (LOWER(t.treatmentstring) LIKE 'pulmonary|ventilation and oxygenation|mechanical ventilation%'
       OR LOWER(t.treatmentstring) LIKE '%endotracheal%'
       OR LOWER(t.treatmentstring) LIKE '%tracheostomy|performed%')
  AND LOWER(t.treatmentstring) NOT LIKE '%non-invasive%'
""").df().dropna(subset=["st_hr"])
tr_vent["et_hr"] = tr_vent.st_hr + 6.0

rch_vent = con.execute(f"""
SELECT CAST(r.patientunitstayid AS BIGINT) AS stay_id, r.respchartoffset / 60.0 AS st_hr
FROM read_csv_auto('{(E_DIR / "respiratoryCharting.csv.gz").as_posix()}', quote='"') r
JOIN read_parquet('{tmp_sids}') c ON CAST(r.patientunitstayid AS BIGINT) = c.stay_id
WHERE r.respchartvaluelabel IN (
    'Tidal Volume (set)', 'Vent Rate', 'Mean Airway Pressure',
    'Peak Insp. Pressure', 'Plateau Pressure', 'Exhaled TV (machine)'
)
  AND r.respchartoffset / 60.0 BETWEEN -48.0 AND 192.0
GROUP BY 1, 2
""").df().dropna(subset=["st_hr"])
rch_vent["et_hr"] = rch_vent.st_hr + 2.0

vent_df = pd.concat([
    rc_care[["stay_id", "st_hr", "et_hr"]],
    tr_vent[["stay_id", "st_hr", "et_hr"]],
    rch_vent[["stay_id", "st_hr", "et_hr"]],
], ignore_index=True)

med_inf = con.execute(f"""
SELECT CAST(f.patientunitstayid AS BIGINT) AS stay_id,
       f.infusionoffset / 60.0 AS st_hr,
       LOWER(f.drugname) AS drug
FROM read_csv_auto('{(E_DIR / "infusionDrug.csv.gz").as_posix()}', quote='"') f
JOIN read_parquet('{tmp_sids}') c ON CAST(f.patientunitstayid AS BIGINT) = c.stay_id
WHERE LOWER(f.drugname) LIKE '%norepinephrine%' OR LOWER(f.drugname) LIKE '%epinephrine%'
   OR LOWER(f.drugname) LIKE '%dopamine%' OR LOWER(f.drugname) LIKE '%dobutamine%'
   OR LOWER(f.drugname) LIKE '%vasopressin%' OR LOWER(f.drugname) LIKE '%propofol%'
   OR LOWER(f.drugname) LIKE '%dexmedetomidine%' OR LOWER(f.drugname) LIKE '%midazolam%'
   OR LOWER(f.drugname) LIKE '%furosemide%' OR LOWER(f.drugname) LIKE '%mannitol%'
   OR LOWER(f.drugname) LIKE '%3% saline%' OR LOWER(f.drugname) LIKE '%hypertonic%'
""").df().dropna(subset=["st_hr"])

MED_PATS = [
    ("norepinephrine", "norepi"), ("epinephrine", "epi"), ("dopamine", "dopa"),
    ("dobutamine", "dobo"), ("vasopressin", "vaso"), ("propofol", "propofol"),
    ("dexmedetomidine", "dex"), ("midazolam", "mido"), ("furosemide", "furosemide"),
    ("mannitol", "mannitol"), ("3% saline", "hts"), ("hypertonic", "hts"),
]
med_rows = []
for pat, fam in MED_PATS:
    if fam == "epi":
        sub = med_inf[med_inf.drug.str.contains("epinephrine", na=False) & (~med_inf.drug.str.contains("norepinephrine", na=False))].copy()
    else:
        sub = med_inf[med_inf.drug.str.contains(pat, na=False)].copy()
    if len(sub):
        sub["fam"] = fam
        sub["et_hr"] = sub.st_hr + 2.0
        med_rows.append(sub[["stay_id", "fam", "st_hr", "et_hr"]])

tr_osmo = con.execute(f"""
SELECT CAST(t.patientunitstayid AS BIGINT) AS stay_id, t.treatmentoffset / 60.0 AS st_hr, LOWER(t.treatmentstring) AS ts
FROM read_csv_auto('{(E_DIR / "treatment.csv.gz").as_posix()}', quote='"') t
JOIN read_parquet('{tmp_sids}') c ON CAST(t.patientunitstayid AS BIGINT) = c.stay_id
WHERE LOWER(t.treatmentstring) LIKE '%mannitol%' OR LOWER(t.treatmentstring) LIKE '%hypertonic%saline%'
   OR LOWER(t.treatmentstring) LIKE '%osmotic%'
""").df().dropna(subset=["st_hr"])
if len(tr_osmo):
    tr_osmo["fam"] = np.where(tr_osmo.ts.str.contains("mannitol"), "mannitol", "hts")
    tr_osmo["et_hr"] = tr_osmo.st_hr + 6.0
    med_rows.append(tr_osmo[["stay_id", "fam", "st_hr", "et_hr"]])

meds_all = pd.concat(med_rows, ignore_index=True)

print("=== [5/5] Saving Clean Direct eICU-CRD v2 Series ===", flush=True)
if Path(tmp_sids).exists():
    Path(tmp_sids).unlink()
for _df in (coh, labs, vits, meds_all, vent_df, rrt_df):
    _df["stay_id"] = pd.to_numeric(_df["stay_id"], errors="raise").astype(np.int64)
coh.to_parquet(OUT / "eicu_v2_cohort.parquet", index=False)
labs.to_parquet(OUT / "eicu_v2_labs.parquet", index=False)
vits.to_parquet(OUT / "eicu_v2_vitals.parquet", index=False)
meds_all.to_parquet(OUT / "eicu_v2_meds.parquet", index=False)
vent_df.to_parquet(OUT / "eicu_v2_vent.parquet", index=False)
rrt_df.to_parquet(OUT / "eicu_v2_rrt.parquet", index=False)
uo_prev_df.to_parquet(OUT / "eicu_v2_uo_prev24.parquet", index=False)

rep = {
    "date": "2026-12-11",
    "elapsed_sec": round(time.time() - t0_all, 1),
    "cohort_stays": int(len(coh)),
    "unique_patients": int(coh.uniquepid.nunique()),
    "hospitals": int(coh.hospitalid.nunique()),
    "charlson_median": round(float(coh.charlson.median()), 1),
    "lab_rows": int(len(labs)),
    "vital_rows": int(len(vits)),
    "med_rows": int(len(meds_all)),
    "vent_rows": int(len(vent_df)),
    "vent_stays": int(vent_df.stay_id.nunique()),
    "rrt_stays": int(rrt_df.stay_id.nunique()),
    "uo_prev24_stays": int(len(uo_prev_df)),
    "lab_medians": {k: round(float(v), 3) for k, v in lab_meds.items()},
    "vital_medians": {k: round(float(v), 3) for k, v in vit_meds.items()},
}
with open(OUT / "rb03a_eicu_extract_report.json", "w", encoding="utf-8") as fh:
    json.dump(rep, fh, ensure_ascii=False, indent=2)
print("SAVED rb03a eICU-CRD v2 direct clean series:", json.dumps({k: rep[k] for k in ("cohort_stays", "unique_patients", "vent_stays", "rrt_stays", "uo_prev24_stays")}, indent=2), flush=True)

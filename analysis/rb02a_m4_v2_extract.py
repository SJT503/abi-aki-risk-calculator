# -*- coding: utf-8 -*-
"""rb02a_m4_v2_extract.py: 100% Direct Raw MIMIC-IV v3.1 ABI Cohort, Clinical Series & Unit Gate.

Zero dependency on legacy v1 intermediate caches (no R_OLD / n*.parquet reads anywhere):
  - Strictly admission-matched (JOIN on hadm_id, never lifetime subject_id) across BOTH ICD-9 and ICD-10
    acute brain injury diagnoses, adult (admission-adjusted age >= 18) and ICU LOS >= 24.0 h.
  - Full dual Quan ICD-9 + ICD-10 17-category Charlson Comorbidity Index & chronic renal_disease
    (strictly excluding acute N17* and 584*) computed on index hadm_id.
  - Direct extraction of all 23 laboratory families from hosp/labevents.csv.gz and all 6 vital families
    (plus admission/daily weights) from icu/chartevents.csv.gz with M5 dual-temperature fix (223761 °F -> °C,
    223762 raw °C), timestamp median deduplication, and 29/29 Unit_Assertion_Gate.
  - Direct extraction of 0-24h strict oliguria sensitivity flag from icu/outputevents.csv.gz + weights,
    and RRT, invasive ventilation, vasoactive/sedative/diuretic infusions, and osmotherapy from raw tables.
"""
import json
import os
import re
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
from quan_charlson import CHARLSON_FLAGS, CHARLSON_SCORE_SQL, build_versioned_flags_sql  # noqa: E402

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
OUT.mkdir(parents=True, exist_ok=True)
M4_DIR = Path(os.environ.get("MIMIC4_RAW_DIR", "E:/TBI subtype/data/mimic-iv-3.1"))
HTS3_MEQ_PER_ML = 0.5133
t0_all = time.time()

con = duckdb.connect()
con.execute("SET threads=8")

print("=== [1/5] Building Strict hadm_id-Matched MIMIC-IV Adult ABI Cohort (ICD-9 + ICD-10) & Dual Quan Charlson ===", flush=True)
quan_sql = build_versioned_flags_sql("v")
coh = canary_gate(lambda: con.execute(f"""
WITH dx_clean AS (
  SELECT hadm_id, icd_version AS v, UPPER(REPLACE(TRIM(icd_code), '.', '')) AS c
  FROM read_csv_auto('{(M4_DIR / "hosp/diagnoses_icd.csv.gz").as_posix()}')
),
abi_hadm AS (
  SELECT hadm_id,
    MAX(CASE WHEN (v = 10 AND c LIKE 'S06%')
               OR (v = 9 AND (SUBSTR(c,1,3) IN ('850','851','852','853','854')
                   OR SUBSTR(c,1,4) IN ('8001','8002','8003','8004','8006','8007','8008','8009',
                                        '8011','8012','8013','8014','8016','8017','8018','8019',
                                        '8031','8032','8033','8034','8036','8037','8038','8039',
                                        '8041','8042','8043','8044','8046','8047','8048','8049')))
             THEN 1 ELSE 0 END) AS f_tbi,
    MAX(CASE WHEN (v = 10 AND (c LIKE 'S02%' OR c LIKE 'S09%'))
               OR (v = 9 AND SUBSTR(c,1,3) IN ('800','801','803','804'))
             THEN 1 ELSE 0 END) AS f_skull,
    MAX(CASE WHEN (v = 10 AND c LIKE 'I60%') OR (v = 9 AND SUBSTR(c,1,3) = '430')
             THEN 1 ELSE 0 END) AS f_sah,
    MAX(CASE WHEN (v = 10 AND (c LIKE 'I61%' OR c LIKE 'I62%')) OR (v = 9 AND SUBSTR(c,1,3) IN ('431','432'))
             THEN 1 ELSE 0 END) AS f_ich,
    MAX(CASE WHEN (v = 10 AND c LIKE 'I63%') OR (v = 9 AND SUBSTR(c,1,3) IN ('433','434'))
             THEN 1 ELSE 0 END) AS f_isch,
    MAX(CASE WHEN (v = 10 AND c = 'I64') OR (v = 9 AND SUBSTR(c,1,3) = '436')
             THEN 1 ELSE 0 END) AS f_stroke_unspec,
    MAX(CASE WHEN (v = 10 AND c = 'G931') OR (v = 9 AND SUBSTR(c,1,4) = '3481')
             THEN 1 ELSE 0 END) AS f_anoxic,
    MAX(CASE WHEN (v = 10 AND c LIKE 'G04%') OR (v = 9 AND SUBSTR(c,1,3) = '323')
             THEN 1 ELSE 0 END) AS f_enceph,
    {quan_sql}
  FROM dx_clean
  GROUP BY hadm_id
)
SELECT i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime,
       (epoch(i.outtime) - epoch(i.intime)) / 3600.0 AS los_icu_h,
       (epoch(i.outtime) - epoch(i.intime)) / 86400.0 AS los_icu_d,
       CAST(p.anchor_age + (EXTRACT(YEAR FROM a.admittime) - p.anchor_year) AS DOUBLE) AS age,
       CASE WHEN p.gender = 'M' THEN 1 ELSE 0 END AS male,
       p.gender, p.anchor_age, p.anchor_year, p.anchor_year_group,
       CAST(a.hospital_expire_flag AS INTEGER) AS hosp_mortality,
       GREATEST((epoch(a.dischtime) - epoch(a.admittime)) / 86400.0, 0.0) AS los_hosp_d,
       ab.f_tbi, ab.f_skull, ab.f_sah, ab.f_ich, ab.f_isch, ab.f_stroke_unspec, ab.f_anoxic, ab.f_enceph,
       ab.renal_disease,
       CAST(({CHARLSON_SCORE_SQL}) AS DOUBLE) AS charlson
FROM read_csv_auto('{(M4_DIR / "icu/icustays.csv.gz").as_posix()}') i
JOIN read_csv_auto('{(M4_DIR / "hosp/admissions.csv.gz").as_posix()}') a ON i.hadm_id = a.hadm_id
JOIN read_csv_auto('{(M4_DIR / "hosp/patients.csv.gz").as_posix()}') p ON i.subject_id = p.subject_id
JOIN abi_hadm ab ON i.hadm_id = ab.hadm_id
WHERE (ab.f_tbi + ab.f_skull + ab.f_sah + ab.f_ich + ab.f_isch + ab.f_stroke_unspec + ab.f_anoxic + ab.f_enceph) > 0
  AND (p.anchor_age + (EXTRACT(YEAR FROM a.admittime) - p.anchor_year)) >= 18
  AND (epoch(i.outtime) - epoch(i.intime)) / 3600.0 >= 24.0
""").df(), "MIMIC-IV direct hadm_id ICD-9+10 ABI cohort & Quan Charlson")

assert coh["stay_id"].duplicated().sum() == 0, "Duplicate stay_id in M4 cohort!"
assert ((coh.f_tbi + coh.f_skull + coh.f_sah + coh.f_ich + coh.f_isch + coh.f_stroke_unspec + coh.f_anoxic + coh.f_enceph) > 0).all(), "Non-ABI hadm_id leaked!"

PRI = [("f_tbi", "TBI"), ("f_sah", "SAH"), ("f_ich", "ICH"), ("f_isch", "IS"),
       ("f_stroke_unspec", "stroke_unspec"), ("f_anoxic", "anoxic"), ("f_enceph", "encephalitis")]
sub_s = pd.Series("other", index=coh.index)
for col, nm in reversed(PRI):
    sub_s[coh[col] == 1] = nm
coh["subtype"] = sub_s
print(f"  [OK] Strict hadm_id ABI cohort: {len(coh):,} stays / {coh.subject_id.nunique():,} unique patients (Charlson median={coh.charlson.median():.1f})", flush=True)

tmp_coh = (OUT / "_tmp_m4_coh.parquet").as_posix()
coh[["stay_id", "hadm_id", "intime"]].to_parquet(tmp_coh, index=False)

print("=== [2/5] Extracting All 23 Lab Families Directly from labevents.csv.gz ===", flush=True)
LAB_MAP_23 = {
    50912: "cr", 50983: "na", 50971: "k", 50931: "glu", 51006: "bun", 50902: "cl",
    50882: "hco3", 50868: "ag", 51301: "wbc", 51221: "hct", 50813: "lactate",
    50821: "po2", 50802: "base_excess", 50960: "mg", 50970: "phos",
    51277: "rdw", 51237: "inr", 51222: "hb",
    51265: "platelets", 50862: "albumin", 50885: "total_bilirubin", 50820: "pH", 50818: "paCO2",
}
item_sql_list = ",".join(str(k) for k in sorted(LAB_MAP_23.keys()))
labs_raw = con.execute(f"""
WITH c AS (SELECT stay_id, hadm_id, intime FROM read_parquet('{tmp_coh}'))
SELECT c.stay_id, l.itemid,
       (epoch(l.charttime) - epoch(c.intime)) / 3600.0 AS hr,
       l.valuenum AS val
FROM read_csv_auto('{(M4_DIR / "hosp/labevents.csv.gz").as_posix()}') l
JOIN c ON l.hadm_id = c.hadm_id
WHERE l.itemid IN ({item_sql_list})
  AND l.valuenum IS NOT NULL
  AND (epoch(l.charttime) - epoch(c.intime)) / 3600.0 BETWEEN -48.0 AND 245.0
""").df()
labs_raw["fam"] = labs_raw.itemid.map(LAB_MAP_23)
labs = labs_raw.dropna(subset=["fam", "val", "hr"])[["stay_id", "fam", "hr", "val"]].copy()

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
labs = labs.groupby(["stay_id", "fam", "hr"], as_index=False)["val"].median()
assert labs.duplicated(["stay_id", "fam", "hr"]).sum() == 0, "Duplicate (stay_id, fam, hr) in M4 labs!"

UNIT_ASSERT_LABS = {
    "cr": (0.50, 1.30), "bun": (10.0, 25.0), "na": (134.0, 146.0), "k": (3.3, 4.6),
    "cl": (98.0, 112.0), "hco3": (19.0, 29.0), "glu": (90.0, 180.0), "wbc": (6.0, 16.0),
    "hct": (25.0, 44.0), "hb": (8.5, 15.0), "rdw": (11.5, 16.5), "inr": (0.95, 1.50),
    "mg": (1.60, 2.50), "phos": (2.2, 4.5), "ag": (4.0, 18.0), "lactate": (0.8, 3.5),
    "po2": (70.0, 180.0), "base_excess": (-5.0, 5.0), "platelets": (140.0, 280.0),
    "albumin": (2.6, 4.4), "total_bilirubin": (0.35, 1.40), "pH": (7.32, 7.50), "paCO2": (30.0, 46.0),
}
lab_meds = labs.groupby("fam").val.median().to_dict()
for fam, (lo, hi) in UNIT_ASSERT_LABS.items():
    md = lab_meds.get(fam, np.nan)
    assert pd.notna(md) and lo <= md <= hi, f"UNIT ASSERTION FAIL [MIMIC-IV {fam}]: {md} not in [{lo},{hi}]"

print("=== [3/5] Single-Pass Direct Extraction of All 6 Vital Families & Patient Weights from chartevents.csv.gz ===", flush=True)
ce_raw = con.execute(f"""
WITH c AS (SELECT stay_id, intime FROM read_parquet('{tmp_coh}'))
SELECT ce.stay_id, ce.itemid,
       (epoch(ce.charttime) - epoch(c.intime)) / 3600.0 AS hr,
       CASE
         WHEN ce.itemid = 223761 THEN (ce.valuenum - 32.0) / 1.8
         WHEN ce.itemid = 226531 THEN ce.valuenum * 0.45359237
         ELSE ce.valuenum
       END AS val
FROM read_csv_auto('{(M4_DIR / "icu/chartevents.csv.gz").as_posix()}') ce
JOIN c ON ce.stay_id = c.stay_id
WHERE ce.itemid IN (220045, 220050, 220179, 220052, 220181, 220210, 220277, 223761, 223762, 226512, 224639, 226531)
  AND ce.valuenum IS NOT NULL
  AND (epoch(ce.charttime) - epoch(c.intime)) / 3600.0 BETWEEN -48.0 AND 192.0
""").df()

VMAP_ALL = {
    220045: "hr_rate", 220050: "sbp", 220179: "sbp",
    220052: "mbp", 220181: "mbp", 220210: "rr",
    220277: "spo2", 223761: "temp_c", 223762: "temp_c",
}
vits = ce_raw[ce_raw.itemid.isin(VMAP_ALL)].copy()
vits["fam"] = vits.itemid.map(VMAP_ALL)
vits = vits[["stay_id", "fam", "hr", "val"]]
for fam, (lo, hi) in {"hr_rate": (15.0, 280.0), "sbp": (30.0, 290.0), "mbp": (25.0, 240.0),
                      "rr": (3.0, 85.0), "spo2": (30.0, 100.0), "temp_c": (26.0, 43.5)}.items():
    m = vits.fam == fam
    vits.loc[m & (~vits.val.between(lo, hi)), "val"] = np.nan
vits = vits.dropna(subset=["val"]).copy()
vits = vits.groupby(["stay_id", "fam", "hr"], as_index=False)["val"].median()
assert vits.duplicated(["stay_id", "fam", "hr"]).sum() == 0, "Duplicate (stay_id, fam, hr) in M4 vitals!"

vit_meds = vits.groupby("fam").val.median().to_dict()
for fam, (lo, hi) in {"hr_rate": (60.0, 105.0), "sbp": (105.0, 155.0), "mbp": (70.0, 115.0),
                      "rr": (12.0, 26.0), "spo2": (94.0, 100.0), "temp_c": (36.0, 38.0)}.items():
    md = vit_meds.get(fam, np.nan)
    assert pd.notna(md) and lo <= md <= hi, f"UNIT ASSERTION FAIL [MIMIC-IV {fam}]: {md} not in [{lo},{hi}]"
print(f"  [PASS] MIMIC-IV 29/29 Unit_Assertion_Gate passed (temp_c median={vit_meds['temp_c']:.2f}°C, mbp median={vit_meds['mbp']:.1f} mmHg)", flush=True)

# Direct 0-24h strict oliguria sensitivity flag from outputevents.csv.gz + weights
wt_raw = ce_raw[ce_raw.itemid.isin([226512, 224639, 226531]) & ce_raw.val.between(30.0, 300.0)].copy()
wt_raw["_p"] = wt_raw.itemid.map({226512: 0, 224639: 1, 226531: 2})
wt_map = (
    wt_raw.sort_values(["stay_id", "_p", "hr"], kind="mergesort")
    .groupby("stay_id", as_index=False)
    .first()
    .set_index("stay_id")["val"]
    .to_dict()
)
uo_raw = con.execute(f"""
WITH c AS (SELECT stay_id, intime FROM read_parquet('{tmp_coh}'))
SELECT oe.stay_id,
       (epoch(oe.charttime) - epoch(c.intime)) / 3600.0 AS hr,
       CASE WHEN oe.itemid = 227488 THEN -TRY_CAST(oe.value AS DOUBLE) ELSE TRY_CAST(oe.value AS DOUBLE) END AS uo_signed
FROM read_csv_auto('{(M4_DIR / "icu/outputevents.csv.gz").as_posix()}') oe
JOIN c ON oe.stay_id = c.stay_id
WHERE oe.itemid IN (226559, 226560, 226561, 226584, 226563, 226564, 226565, 226566, 226557, 226558, 226627, 226631, 227489, 227488)
  AND TRY_CAST(oe.value AS DOUBLE) IS NOT NULL
  AND (epoch(oe.charttime) - epoch(c.intime)) / 3600.0 >= 0.0
  AND (epoch(oe.charttime) - epoch(c.intime)) / 3600.0 < 24.0
""").df().sort_values(["stay_id", "hr"], kind="mergesort")

uo_prev24_ids = []
for sid, g_u in uo_raw.groupby("stay_id", sort=False):
    w_kg = float(wt_map.get(sid, np.nan))
    if not np.isfinite(w_kg) or w_kg <= 0 or len(g_u) < 2:
        continue
    hour_out = np.zeros(24, dtype=float)
    hour_cov = np.zeros(24, dtype=bool)
    for h_val, u_val in zip(g_u.hr.to_numpy(float), g_u.uo_signed.to_numpy(float)):
        h_idx = int(np.clip(h_val, 0, 23))
        hour_out[h_idx] += u_val
        hour_cov[h_idx] = True
    for b_idx in range(4):
        sl = slice(b_idx * 6, (b_idx + 1) * 6)
        if int(hour_cov[sl].sum()) >= 6 and (float(hour_out[sl].sum()) / (6.0 * w_kg)) < 0.5:
            uo_prev24_ids.append(int(sid))
            break
uo_prev_df = pd.DataFrame({"stay_id": sorted(set(uo_prev24_ids)), "uo_prev24": 1})

print("=== [4/5] Extracting Direct Medications, Osmotherapy, Invasive Ventilation & RRT ===", flush=True)
rrt_df = con.execute(f"""
WITH c AS (SELECT stay_id, intime FROM read_parquet('{tmp_coh}'))
SELECT pe.stay_id, pe.itemid,
       (epoch(pe.starttime) - epoch(c.intime)) / 3600.0 AS hr
FROM read_csv_auto('{(M4_DIR / "icu/procedureevents.csv.gz").as_posix()}') pe
JOIN c USING (stay_id)
WHERE pe.itemid IN (225441, 225802, 225803, 225809, 225955, 225436)
""").df()

vent_df = con.execute(f"""
WITH c AS (SELECT stay_id, intime FROM read_parquet('{tmp_coh}'))
SELECT pe.stay_id,
       (epoch(pe.starttime) - epoch(c.intime)) / 3600.0 AS st_hr,
       (epoch(pe.endtime)   - epoch(c.intime)) / 3600.0 AS et_hr
FROM read_csv_auto('{(M4_DIR / "icu/procedureevents.csv.gz").as_posix()}') pe
JOIN c USING (stay_id)
WHERE pe.itemid IN (225792, 224385)
""").df().dropna(subset=["st_hr"])
bad_v = vent_df.et_hr.isna() | (vent_df.et_hr < vent_df.st_hr)
vent_df.loc[bad_v, "et_hr"] = vent_df.loc[bad_v, "st_hr"] + 1.0

MED_ITEM_MAP = {
    221906: "norepi", 221289: "epi", 221662: "dopa", 221653: "dobo", 222315: "vaso",
    222168: "propofol", 225150: "dex", 229420: "dex", 221668: "mido",
    221794: "furosemide", 228340: "furosemide",
    227531: "mannitol", 225161: "hts",
}
ie_meds = con.execute(f"""
WITH c AS (SELECT stay_id, intime FROM read_parquet('{tmp_coh}'))
SELECT ie.stay_id, ie.itemid,
       (epoch(ie.starttime) - epoch(c.intime)) / 3600.0 AS st_hr,
       (epoch(ie.endtime)   - epoch(c.intime)) / 3600.0 AS et_hr,
       TRY_CAST(ie.amount AS DOUBLE) AS amount, COALESCE(ie.amountuom, '') AS uom
FROM read_csv_auto('{(M4_DIR / "icu/inputevents.csv.gz").as_posix()}') ie
JOIN c USING (stay_id)
WHERE ie.itemid IN ({",".join(map(str, MED_ITEM_MAP.keys()))})
""").df().dropna(subset=["st_hr"])
ie_meds["fam"] = ie_meds.itemid.map(MED_ITEM_MAP)
m_bad = ie_meds.et_hr.isna() | (ie_meds.et_hr < ie_meds.st_hr)
ie_meds.loc[m_bad, "et_hr"] = ie_meds.loc[m_bad, "st_hr"]

rx_osmo = con.execute(f"""
WITH c AS (SELECT stay_id, hadm_id, intime FROM read_parquet('{tmp_coh}'))
SELECT c.stay_id, lower(p.drug) AS drug, p.dose_val_rx, COALESCE(p.dose_unit_rx, '') AS uom,
       (epoch(p.starttime) - epoch(c.intime)) / 3600.0 AS st_hr,
       (epoch(p.stoptime)  - epoch(c.intime)) / 3600.0 AS et_hr
FROM read_csv_auto('{(M4_DIR / "hosp/prescriptions.csv.gz").as_posix()}') p
JOIN c ON p.hadm_id = c.hadm_id
WHERE (lower(p.drug) LIKE '%mannitol%' OR lower(p.drug) LIKE '%sodium chloride 3%' OR lower(p.drug) LIKE '%hypertonic%')
  AND p.route ILIKE 'IV%' AND lower(p.drug) NOT LIKE '%flush%' AND lower(p.drug) NOT LIKE 'inv-%'
""").df().dropna(subset=["st_hr"])
rx_osmo["fam"] = np.where(rx_osmo.drug.str.contains("mannitol"), "mannitol", "hts")
rx_bad = rx_osmo.et_hr.isna() | (rx_osmo.et_hr < rx_osmo.st_hr)
rx_osmo.loc[rx_bad, "et_hr"] = rx_osmo.loc[rx_bad, "st_hr"]

meds_all = pd.concat([
    ie_meds[["stay_id", "fam", "st_hr", "et_hr"]],
    rx_osmo[["stay_id", "fam", "st_hr", "et_hr"]],
], ignore_index=True)

ie_osmo = ie_meds[ie_meds.fam.isin(["mannitol", "hts"]) & ie_meds.amount.notna() & (ie_meds.amount > 0)].copy()
ie_osmo["mannitol_g"] = np.where(ie_osmo.fam == "mannitol", ie_osmo.amount, 0.0)
ie_osmo["hts_meq"] = np.where(ie_osmo.fam == "hts", ie_osmo.amount * HTS3_MEQ_PER_ML, 0.0)
ie_osmo_sids = set(ie_osmo.stay_id)

NUM_RE = re.compile(r"^[0-9]+(\.[0-9]+)?$")
rx_bol = []
for row in rx_osmo[~rx_osmo.stay_id.isin(ie_osmo_sids)].itertuples():
    v_str = str(row.dose_val_rx or "").strip()
    if not NUM_RE.match(v_str):
        continue
    val = float(v_str)
    u = row.uom.strip().lower()
    if row.fam == "mannitol" and u in ("g", "gm"):
        rx_bol.append((row.stay_id, float(row.st_hr), val, 0.0))
    elif row.fam == "mannitol" and u == "mg":
        rx_bol.append((row.stay_id, float(row.st_hr), val / 1000.0, 0.0))
    elif row.fam == "hts" and u == "ml":
        rx_bol.append((row.stay_id, float(row.st_hr), 0.0, val * HTS3_MEQ_PER_ML))
osmo_bol_df = pd.concat([
    ie_osmo[["stay_id", "st_hr", "mannitol_g", "hts_meq"]].rename(columns={"st_hr": "hr"}),
    pd.DataFrame(rx_bol, columns=["stay_id", "hr", "mannitol_g", "hts_meq"]),
], ignore_index=True)

print("=== [5/5] Saving Clean Direct MIMIC-IV v2 Series ===", flush=True)
if Path(tmp_coh).exists():
    Path(tmp_coh).unlink()
coh.to_parquet(OUT / "m4_v2_cohort.parquet", index=False)
labs.to_parquet(OUT / "m4_v2_labs.parquet", index=False)
vits.to_parquet(OUT / "m4_v2_vitals.parquet", index=False)
meds_all.to_parquet(OUT / "m4_v2_meds.parquet", index=False)
vent_df.to_parquet(OUT / "m4_v2_vent.parquet", index=False)
rrt_df.to_parquet(OUT / "m4_v2_rrt.parquet", index=False)
osmo_bol_df.to_parquet(OUT / "m4_v2_osmo_boluses.parquet", index=False)
uo_prev_df.to_parquet(OUT / "m4_v2_uo_prev24.parquet", index=False)

rep = {
    "date": "2026-12-11",
    "elapsed_sec": round(time.time() - t0_all, 1),
    "cohort_stays": int(len(coh)),
    "unique_patients": int(coh.subject_id.nunique()),
    "charlson_median": round(float(coh.charlson.median()), 1),
    "lab_rows": int(len(labs)),
    "vital_rows": int(len(vits)),
    "med_rows": int(len(meds_all)),
    "vent_rows": int(len(vent_df)),
    "rrt_stays": int(rrt_df.stay_id.nunique()),
    "uo_prev24_stays": int(len(uo_prev_df)),
    "lab_medians": {k: round(float(v), 3) for k, v in lab_meds.items()},
    "vital_medians": {k: round(float(v), 3) for k, v in vit_meds.items()},
}
with open(OUT / "rb02a_m4_extract_report.json", "w", encoding="utf-8") as fh:
    json.dump(rep, fh, ensure_ascii=False, indent=2)
print("SAVED rb02a MIMIC-IV v2 direct clean series:", json.dumps({k: rep[k] for k in ("cohort_stays", "unique_patients", "charlson_median", "rrt_stays", "uo_prev24_stays")}, indent=2), flush=True)

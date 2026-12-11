# -*- coding: utf-8 -*-
"""rb01a_jinhua_v2_extract.py: Clean JinhuaNSICU v2 Cohort & Raw Clinical Series Extraction.

Fixes J1 (true NSICU 'ICU单元治疗' episodes + transfer fallback), J2 ([st, et] intervals for
invasive ventilation & vasoactive/sedative infusions), J3 (mannitol g & 10% NaCl HTS mEq doses),
J4 (stay-specific mortality & admission consciousness/pupil baseline), and J5 (all 6 vitals incl.
Temperature °C & paired MBP, weight, and 23 lab families with Magnesium *2.4305, Albumin /10,
Total Bilirubin /17.104 + mandatory Unit_Assertion_Gate).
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

gate(__file__)

DATA = Path(os.environ.get("JINHUA_RAW_DIR", "F:/JinhuaNSICU/JinhuaNSICU_db_extracted/JinhuaNSICU_db/data")).as_posix()
OUT = ROOT / "results" / "route_b_v2"
OUT.mkdir(parents=True, exist_ok=True)

HTS10_MEQ_PER_ML = 100.0 / 58.4428  # 10% NaCl = 1.71107 mEq Na/mL
t0_all = time.time()
con = duckdb.connect()
con.execute("SET threads=8")

print("=== [1/4] Adult ABI Cohort & True NSICU Episodes (J1 + J4 Fixed) ===", flush=True)
coh_raw = canary_gate(lambda: con.execute(f"""
WITH dx AS (
  SELECT hadm_id,
    MAX(CASE WHEN diagnostic_code LIKE 'S06%' THEN 1 ELSE 0 END) f_tbi,
    MAX(CASE WHEN diagnostic_code LIKE 'S02%' OR diagnostic_code LIKE 'S09%' THEN 1 ELSE 0 END) f_skull,
    MAX(CASE WHEN diagnostic_code LIKE 'I60%' THEN 1 ELSE 0 END) f_sah,
    MAX(CASE WHEN diagnostic_code LIKE 'I61%' OR diagnostic_code LIKE 'I62%' THEN 1 ELSE 0 END) f_ich,
    MAX(CASE WHEN diagnostic_code LIKE 'I63%' THEN 1 ELSE 0 END) f_isch,
    MAX(CASE WHEN diagnostic_code LIKE 'I64%' THEN 1 ELSE 0 END) f_stroke_unspec,
    MAX(CASE WHEN diagnostic_code LIKE 'G93.1%' OR diagnostic_code LIKE 'G931%' THEN 1 ELSE 0 END) f_anoxic,
    MAX(CASE WHEN diagnostic_code LIKE 'G04%' THEN 1 ELSE 0 END) f_enceph
  FROM read_csv_auto('{DATA}/diagnosis.csv', all_varchar=true)
  GROUP BY 1
), fp AS (
  SELECT subject_id, hadm_id, patient_gender, try_cast(age AS DOUBLE) age,
         try_cast(admittime_base AS DOUBLE) admit_base, try_cast(dischtime_base AS DOUBLE) disch_base,
         admission_department, discharge_type
  FROM read_csv_auto('{DATA}/medical_record_front_page.csv', all_varchar=true)
)
SELECT fp.subject_id, dx.*, fp.patient_gender, fp.age, fp.admit_base, fp.disch_base,
       fp.admission_department, fp.discharge_type
FROM dx JOIN fp USING (hadm_id)
WHERE fp.age >= 18
  AND (f_tbi+f_skull+f_sah+f_ich+f_isch+f_stroke_unspec+f_anoxic+f_enceph > 0)
""").df(), "Jinhua adult ABI cohort query")

mr_df = con.execute(f"""
SELECT hadm_id, try_cast(dischtime_base AS DOUBLE) mr_disch, physical_examination
FROM read_csv_auto('{DATA}/medical_record.csv', all_varchar=true)
""").df().drop_duplicates("hadm_id")
mr_disch_map = mr_df.dropna(subset=["mr_disch"]).set_index("hadm_id").mr_disch.to_dict()
fp_disch_map = coh_raw.dropna(subset=["disch_base"]).set_index("hadm_id").disch_base.to_dict()


def parse_neuro_exam(txt):
    if not isinstance(txt, str) or not txt.strip():
        return "unknown", np.nan
    if any(k in txt for k in ("深昏迷", "中昏迷", "浅昏迷", "昏迷")):
        cons = "coma"
    elif any(k in txt for k in ("昏睡", "嗜睡", "意识模糊", "谵妄", "朦胧", "神志淡漠")):
        cons = "drowsy_stupor"
    elif any(k in txt for k in ("意识清醒", "意识清楚", "神志清楚", "神志清")):
        cons = "alert"
    else:
        cons = "unknown"
    if any(k in txt for k in ("瞳孔不等大", "瞳孔散大", "对光反射消失", "对光反射迟钝", "光反射消失", "光反射迟钝")):
        pup = 1.0
    elif any(k in txt for k in ("等大等圆", "等圆等大", "对光反射灵敏", "光反射灵敏", "左灵敏")):
        pup = 0.0
    else:
        pup = np.nan
    return cons, pup


neuro_parsed = mr_df.set_index("hadm_id").physical_examination.map(parse_neuro_exam)
cons_map = {k: v[0] for k, v in neuro_parsed.items()}
pup_map = {k: v[1] for k, v in neuro_parsed.items()}

u_ord = con.execute(f"""
SELECT hadm_id, try_cast(starttime_base AS DOUBLE) st, try_cast(endtime_base AS DOUBLE) et
FROM read_csv_auto('{DATA}/orders.csv', all_varchar=true)
WHERE order_content = 'ICU单元治疗'
""").df().dropna(subset=["st"])
u_ord = u_ord[u_ord.hadm_id.isin(set(coh_raw.hadm_id))].sort_values(["hadm_id", "st", "et"])

ep_map = {}
for hadm, g in u_ord.groupby("hadm_id"):
    segs = []
    d_fb = mr_disch_map.get(hadm, fp_disch_map.get(hadm, np.nan))
    for st, et in zip(g.st, g.et):
        st = float(st)
        et = float(d_fb) if (pd.isna(et) or float(et) < st) and pd.notna(d_fb) and float(d_fb) >= st else (float(et) if pd.notna(et) and float(et) >= st else st)
        if not segs:
            segs.append([st, et])
        elif st <= segs[-1][1] + 120.0:
            segs[-1][1] = max(segs[-1][1], et)
        else:
            segs.append([st, et])
    ep_map[hadm] = (segs[0][0], segs[0][1], "orders_icu_unit")

tr_df = con.execute(f"""
SELECT hadm_id, try_cast(outtime_base AS DOUBLE) outtime, out_department, transfer_department
FROM read_csv_auto('{DATA}/transfer.csv', all_varchar=true)
""").df()


def is_icu_dept(s):
    return s.fillna("").str.contains("重症") | s.fillna("").str.lower().str.contains("intensive")


for hadm, g in tr_df[tr_df.hadm_id.isin(set(coh_raw.hadm_id) - set(ep_map.keys()))].groupby("hadm_id"):
    g = g.sort_values("outtime").reset_index(drop=True)
    in_rows = g[is_icu_dept(g.transfer_department)]
    if not len(in_rows):
        continue
    i0 = in_rows.index[0]
    icu_st = float(g.loc[i0, "outtime"])
    out_rows = g[(g.index > i0) & is_icu_dept(g.out_department)]
    d_fb = mr_disch_map.get(hadm, fp_disch_map.get(hadm, np.nan))
    icu_et = float(g.loc[out_rows.index[0], "outtime"]) if len(out_rows) else float(d_fb)
    if pd.notna(icu_et) and icu_et >= icu_st:
        ep_map[hadm] = (icu_st, icu_et, "transfer_gicu_fallback")

ep_df = pd.DataFrame([(k, v[0], v[1], v[2]) for k, v in ep_map.items()],
                     columns=["hadm_id", "icu_start", "icu_end", "icu_source"])
coh_with_icu = coh_raw.merge(ep_df, on="hadm_id", how="inner")
coh_with_icu["los_icu_h"] = (coh_with_icu.icu_end - coh_with_icu.icu_start) / 60.0
coh = coh_with_icu[coh_with_icu.los_icu_h >= 24.0].copy()

coh["male"] = (coh.patient_gender == "男").astype(int)
coh["disch_final"] = coh.hadm_id.map(mr_disch_map).fillna(coh.disch_base)
coh["los_hosp_d"] = ((coh.disch_final - coh.admit_base) / 1440.0).clip(lower=0.0)
coh["los_icu_d"] = coh.los_icu_h / 24.0
coh["hosp_mortality"] = (coh.discharge_type == "死亡").astype(int)
coh["neuro_consciousness"] = coh.hadm_id.map(cons_map).fillna("unknown")
coh["pupil_abnormal"] = coh.hadm_id.map(pup_map)

PRI = [("f_tbi", "TBI"), ("f_sah", "SAH"), ("f_ich", "ICH"), ("f_isch", "IS"),
       ("f_stroke_unspec", "stroke_unspec"), ("f_anoxic", "anoxic"), ("f_enceph", "encephalitis")]
sub_s = pd.Series("other", index=coh.index)
for col, nm in reversed(PRI):
    sub_s[coh[col] == 1] = nm
coh["subtype"] = sub_s

print("=== [2/4] Quan ICD-10 Charlson (Chronic Renal excl N17) ===", flush=True)
C10 = {
    "myocardial_infarct": ["I21", "I22", "I252"],
    "congestive_heart_failure": ["I50", "I110", "I130", "I132"],
    "peripheral_vascular_disease": ["I70", "I71", "I731", "I738", "I739", "R02", "Z958", "Z959"],
    "cerebrovascular_disease": ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69", "G45", "G46"],
    "dementia": ["F00", "F01", "F02", "F03", "G30", "G311", "F051"],
    "chronic_pulmonary_disease": ["J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47", "J60", "J61", "J62",
                                  "J63", "J64", "J65", "J66", "J67", "J684", "J701", "I278", "I279"],
    "rheumatic_disease": ["M05", "M06", "M315", "M32", "M33", "M34", "M351", "M353", "M360"],
    "peptic_ulcer_disease": ["K25", "K26", "K27", "K28"],
    "mild_liver_disease": ["B18", "K702", "K703", "K713", "K714", "K715", "K717", "K73", "K74",
                           "K760", "K762", "K763", "K764", "Z944"],
    "diabetes_without_cc": ["E109", "E119", "E139", "E149"],
    "diabetes_with_cc": ["E100", "E101", "E102", "E103", "E104", "E105", "E106", "E107", "E108",
                         "E110", "E111", "E112", "E113", "E114", "E115", "E116", "E117", "E118",
                         "E130", "E131", "E132", "E133", "E134", "E135", "E136", "E137", "E138",
                         "E140", "E141", "E142", "E143", "E144", "E145", "E146", "E147", "E148"],
    "paraplegia": ["G81", "G82", "G830", "G831", "G832", "G833", "G834", "G838", "G839"],
    "renal_disease": ["I12", "I13", "N032", "N033", "N034", "N035", "N036", "N037",
                      "N052", "N053", "N054", "N055", "N056", "N057", "N18", "N19", "N25",
                      "Z490", "Z491", "Z492", "Z940"],
    "malignant_cancer": [],
    "severe_liver_disease": ["K704", "K72", "K766", "K767", "I850", "I859", "I864", "I982"],
    "metastatic_solid_tumor": ["C77", "C78", "C79"],
    "aids": ["B20", "B21", "B22", "B23", "B24"],
}


def prefix_of(c):
    c = c.strip().upper().replace(".", "")
    out = ""
    for ch_ in c:
        if ch_.isalpha() and len(out) == 0:
            out += ch_
        elif ch_.isdigit() and len(out) >= 1:
            out += ch_
        else:
            break
    return out


coh_hadm_set = set(coh.hadm_id)
dxs = con.execute(f"SELECT hadm_id, diagnostic_code FROM read_csv_auto('{DATA}/diagnosis.csv', all_varchar=true)").df()
dxs = dxs[dxs.hadm_id.isin(coh_hadm_set)]
flags = {k: set() for k in C10}
for hadm, code in zip(dxs.hadm_id, dxs.diagnostic_code):
    if not isinstance(code, str):
        continue
    p = prefix_of(code)
    if not p:
        continue
    for k, pats in C10.items():
        if any(p == q or (p.startswith(q) and len(q) >= 3) for q in pats):
            flags[k].add(hadm)
    if p[0] == "C":
        num = "".join(ch_ for ch_ in p[1:3] if ch_.isdigit())
        if len(num) == 2 and 0 <= int(num) <= 76:
            flags["malignant_cancer"].add(hadm)

ch_df = pd.DataFrame({"hadm_id": list(coh.hadm_id)})
for k in C10:
    ch_df[k] = ch_df.hadm_id.isin(flags[k]).astype(int)
ch_df["charlson"] = (
    ch_df.myocardial_infarct + ch_df.congestive_heart_failure + ch_df.peripheral_vascular_disease
    + ch_df.cerebrovascular_disease + ch_df.dementia + ch_df.chronic_pulmonary_disease
    + ch_df.rheumatic_disease + ch_df.peptic_ulcer_disease
    + np.maximum(ch_df.mild_liver_disease, 3 * ch_df.severe_liver_disease)
    + np.maximum(2 * ch_df.diabetes_with_cc, ch_df.diabetes_without_cc)
    + np.maximum(2 * ch_df.malignant_cancer, 6 * ch_df.metastatic_solid_tumor)
    + 2 * ch_df.paraplegia + 2 * ch_df.renal_disease + 6 * ch_df.aids
)
coh = coh.merge(ch_df[["hadm_id", "charlson", "renal_disease", "diabetes_without_cc", "diabetes_with_cc"]],
                on="hadm_id", how="left")

print("=== [3/4] 23 Lab Families & 6 Vital Families + Unit_Assertion_Gate ===", flush=True)
tmp_h = (OUT / "_tmp_jinhua_hadms.parquet").as_posix()
coh[["hadm_id"]].to_parquet(tmp_h, index=False)

LAB_ITEMS = {
    "cr": ["肌酐", "肌酐[干化学]"], "bun": ["尿素氮", "尿素氮(尿素)"], "na": ["钠"], "k": ["钾"],
    "cl": ["氯"], "hco3": ["实际碳酸氢根"], "glu": ["葡萄糖"], "wbc": ["白细胞"],
    "hct": ["红细胞压积"], "hb": ["血红蛋白"], "rdw": ["红细胞分布宽度"], "inr": ["国际标准化比值"],
    "mg": ["镁", "镁[干化学]"], "phos": ["磷"], "ag": ["阴离子间隙"], "lactate": ["乳酸"],
    "po2": ["氧分压"], "base_excess": ["剩余碱", "标准剩余碱"],
    "platelets": ["血小板", "血小板总数"], "albumin": ["白蛋白"],
    "total_bilirubin": ["总胆红素"], "pH": ["酸碱度"], "paCO2": ["二氧化碳分压"],
}
cond_lab = " OR ".join([f"l.inspection_name = '{it}'" for its in LAB_ITEMS.values() for it in its])
labs = con.execute(f"""
SELECT l.hadm_id, l.inspection_name, COALESCE(l.inspection_entity, '') AS unit_str,
       try_cast(l.test_results_quantitative AS DOUBLE) AS val,
       try_cast(l.report_time_base AS DOUBLE) AS tmin
FROM read_csv_auto('{DATA}/laboratory_test.csv', all_varchar=true) l
JOIN read_parquet('{tmp_h}') h USING (hadm_id)
WHERE ({cond_lab})
""").df().dropna(subset=["val", "tmin"])

labs = labs[~((labs.inspection_name == "白蛋白") & (labs.unit_str == "%"))]
labs = labs[~((labs.inspection_name == "白细胞") & (labs.unit_str == "/uL"))].copy()
labs["fam"] = labs.inspection_name.map({it: f for f, its in LAB_ITEMS.items() for it in its})

for fam, fac in {"cr": 1.0 / 88.4, "bun": 2.801, "glu": 18.016, "hb": 0.1,
                 "mg": 2.4305, "phos": 3.097, "albumin": 0.1, "total_bilirubin": 1.0 / 17.104}.items():
    m = labs.fam == fam
    labs.loc[m, "val"] = labs.loc[m, "val"] * fac
if labs.loc[labs.fam == "hct", "val"].median() < 1.5:
    labs.loc[labs.fam == "hct", "val"] *= 100.0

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
    assert pd.notna(md) and lo <= md <= hi, f"UNIT ASSERTION FAIL [Jinhua {fam}]: {md} not in [{lo},{hi}]"

vits_raw = con.execute(f"""
SELECT v.hadm_id, v.subcategory_name_en AS subcat,
       try_cast(v.value AS DOUBLE) AS val, try_cast(v.charttime_base AS DOUBLE) AS tmin
FROM read_csv_auto('{DATA}/vital_signs.csv', all_varchar=true) v
JOIN read_parquet('{tmp_h}') h USING (hadm_id)
WHERE v.subcategory_name_en IN ('Pulse','Sbp','Dbp','Respiratory','Spo2','Temperature','Weight')
""").df().dropna(subset=["val", "tmin"])

wt_df = vits_raw[(vits_raw.subcat == "Weight") & vits_raw.val.between(30.0, 300.0)].sort_values(["hadm_id", "tmin"])
coh["weight_kg"] = coh.hadm_id.map(wt_df.groupby("hadm_id").val.first().to_dict())

VMAP = {"Pulse": "hr_rate", "Sbp": "sbp", "Dbp": "dbp", "Respiratory": "rr", "Spo2": "spo2", "Temperature": "temp_c"}
vits = vits_raw[vits_raw.subcat.isin(VMAP)].copy()
vits["fam"] = vits.subcat.map(VMAP)
for fam, (lo, hi) in {"hr_rate": (15.0, 280.0), "sbp": (30.0, 290.0), "dbp": (15.0, 210.0),
                      "rr": (3.0, 85.0), "spo2": (30.0, 100.0), "temp_c": (26.0, 43.5)}.items():
    m = vits.fam == fam
    vits.loc[m & (~vits.val.between(lo, hi)), "val"] = np.nan
vits = vits.dropna(subset=["val"]).copy()

sbp_p = vits[vits.fam == "sbp"].groupby(["hadm_id", "tmin"]).val.median().rename("sbp_v")
dbp_p = vits[vits.fam == "dbp"].groupby(["hadm_id", "tmin"]).val.median().rename("dbp_v")
bp_pair = pd.concat([sbp_p, dbp_p], axis=1).dropna()
bp_pair["val"] = (bp_pair.sbp_v + 2.0 * bp_pair.dbp_v) / 3.0
bp_pair = bp_pair[bp_pair.val.between(25.0, 240.0)].reset_index()
bp_pair["fam"] = "mbp"
vits = pd.concat([vits[vits.fam != "dbp"][["hadm_id", "fam", "tmin", "val"]],
                  bp_pair[["hadm_id", "fam", "tmin", "val"]]], ignore_index=True)
vits = vits.groupby(["hadm_id", "fam", "tmin"], as_index=False)["val"].median()

vit_meds = vits.groupby("fam").val.median().to_dict()
for fam, (lo, hi) in {"hr_rate": (60.0, 105.0), "sbp": (105.0, 155.0), "mbp": (75.0, 115.0),
                      "rr": (12.0, 26.0), "spo2": (94.0, 100.0), "temp_c": (36.0, 38.0)}.items():
    md = vit_meds.get(fam, np.nan)
    assert pd.notna(md) and lo <= md <= hi, f"UNIT ASSERTION FAIL [Jinhua {fam}]: {md} not in [{lo},{hi}]"
print(f"  [PASS] 29/29 Unit_Assertion_Gate checks passed (23 labs + 6 vitals)", flush=True)

print("=== [4/4] Active Medications, Quantitative Osmotherapy, Ventilation & RRT ===", flush=True)
t0_map = coh.set_index("hadm_id").icu_start.to_dict()

rrt_df = con.execute(f"""
SELECT o.hadm_id, try_cast(o.starttime_base AS DOUBLE) AS stmin, o.order_content
FROM read_csv_auto('{DATA}/orders.csv', all_varchar=true) o
JOIN read_parquet('{tmp_h}') h USING (hadm_id)
WHERE (o.order_content ILIKE '%血液净化%' OR (o.order_content ILIKE '%透析%' AND o.order_content NOT ILIKE '%腹膜%'))
  AND o.order_content NOT ILIKE '%导管%' AND o.order_content NOT ILIKE '%置管%' AND o.order_content NOT ILIKE '%护理%'
""").df().dropna(subset=["stmin"])
rrt_df["hr"] = (rrt_df.stmin - rrt_df.hadm_id.map(t0_map)) / 60.0

vent_df = con.execute(f"""
SELECT o.hadm_id, try_cast(o.starttime_base AS DOUBLE) AS stmin,
       try_cast(o.endtime_base AS DOUBLE) AS etmin, o.order_content
FROM read_csv_auto('{DATA}/orders.csv', all_varchar=true) o
JOIN read_parquet('{tmp_h}') h USING (hadm_id)
WHERE ((o.order_content ILIKE '%呼吸机%' AND o.order_content NOT ILIKE '%无创%')
       OR o.order_content ILIKE '%气管插管%')
""").df().dropna(subset=["stmin"])
vent_df["st_hr"] = (vent_df.stmin - vent_df.hadm_id.map(t0_map)) / 60.0
vent_df["et_hr"] = (vent_df.etmin - vent_df.hadm_id.map(t0_map)) / 60.0
bad_et = vent_df.et_hr.isna() | (vent_df.et_hr < vent_df.st_hr)
vent_df.loc[bad_et, "et_hr"] = vent_df.loc[bad_et, "st_hr"] + 1.0

meds_df = con.execute(f"""
SELECT m.hadm_id, m.medication_common_name AS mname,
       try_cast(m.single_dose AS DOUBLE) AS dose,
       COALESCE(m.medication_dose_unit, '') AS unit_cn,
       COALESCE(m.medication_frequency, '') AS freq,
       COALESCE(m.drug_specifications, '') AS spec,
       try_cast(m.starttime_base AS DOUBLE) AS stmin,
       try_cast(m.endtime_base AS DOUBLE) AS etmin
FROM read_csv_auto('{DATA}/medication.csv', all_varchar=true) m
JOIN read_parquet('{tmp_h}') h USING (hadm_id)
WHERE m.medication_common_name ILIKE '%去甲肾上腺素%'
   OR m.medication_common_name ILIKE '%肾上腺素%'
   OR m.medication_common_name ILIKE '%多巴胺%'
   OR m.medication_common_name ILIKE '%多巴酚丁胺%'
   OR m.medication_common_name ILIKE '%血管加压素%'
   OR m.medication_common_name ILIKE '%垂体后叶%'
   OR m.medication_common_name ILIKE '%丙泊酚%'
   OR m.medication_common_name ILIKE '%右美托咪定%'
   OR m.medication_common_name ILIKE '%咪达唑仑%'
   OR (m.medication_common_name ILIKE '%呋塞米%' AND m.medication_common_name NOT ILIKE '%片%')
   OR m.medication_common_name ILIKE '%甘露醇%'
   OR m.medication_common_name ILIKE '%浓氯化钠%'
   OR m.medication_common_name ILIKE '%高渗%'
""").df().dropna(subset=["stmin"])


def classify_med(n):
    if not isinstance(n, str):
        return None
    if "去甲肾上腺素" in n:
        return "norepi"
    if "异丙肾上腺素" in n:
        return None
    if "肾上腺素" in n:
        return "epi"
    if "多巴酚丁胺" in n:
        return "dobo"
    if "多巴胺" in n:
        return "dopa"
    if "血管加压素" in n or "垂体后叶" in n:
        return "vaso"
    if "丙泊酚" in n:
        return "propofol"
    if "右美托咪定" in n:
        return "dex"
    if "咪达唑仑" in n:
        return "mido"
    if "呋塞米" in n:
        return "furosemide"
    if "甘露醇" in n:
        return "mannitol"
    if "浓氯化钠" in n or "高渗" in n:
        return "hts"
    return None


meds_df["fam"] = meds_df.mname.map(classify_med)
meds_df = meds_df.dropna(subset=["fam"]).copy()
meds_df["st_hr"] = (meds_df.stmin - meds_df.hadm_id.map(t0_map)) / 60.0
meds_df["et_hr"] = (meds_df.etmin - meds_df.hadm_id.map(t0_map)) / 60.0
m_bad = meds_df.et_hr.isna() | (meds_df.et_hr < meds_df.st_hr)
meds_df.loc[m_bad, "et_hr"] = meds_df.loc[m_bad, "st_hr"]

FREQ_STEP_H = {"q4h": 4.0, "q6h": 6.0, "qid": 6.0, "q8h": 8.0, "tid": 8.0, "q12h": 12.0, "bid": 12.0, "qd": 24.0}
osmo_boluses = []
for row in meds_df[meds_df.fam.isin(["mannitol", "hts"])].itertuples():
    if pd.isna(row.dose) or row.dose <= 0:
        continue
    if row.fam == "mannitol":
        if "毫升" in row.unit_cn or "ml" in row.unit_cn.lower():
            amt_g = float(row.dose) * 0.20
        elif "克" in row.unit_cn or row.unit_cn.lower() == "g":
            amt_g = float(row.dose)
        else:
            continue
        amt_meq = 0.0
    else:
        if "毫升" in row.unit_cn or "ml" in row.unit_cn.lower():
            fac = 0.5133 if ("3%" in row.mname or "3%" in row.spec) else HTS10_MEQ_PER_ML
            amt_meq = float(row.dose) * fac
        elif "克" in row.unit_cn or row.unit_cn.lower() == "g":
            amt_meq = float(row.dose) * 1000.0 / 58.4428
        else:
            continue
        amt_g = 0.0
    step = FREQ_STEP_H.get(row.freq.strip().lower(), None)
    st_h, et_h = float(row.st_hr), min(float(row.et_hr), 168.0)
    if step is None or et_h <= st_h + 0.5:
        if -24.0 <= st_h <= 168.0:
            osmo_boluses.append((row.hadm_id, st_h, amt_g, amt_meq))
    else:
        t_cur = st_h
        while t_cur <= et_h + 1e-6:
            if -24.0 <= t_cur <= 168.0:
                osmo_boluses.append((row.hadm_id, t_cur, amt_g, amt_meq))
            t_cur += step
osmo_bol_df = pd.DataFrame(osmo_boluses, columns=["hadm_id", "hr", "mannitol_g", "hts_meq"])

labs["hr"] = (labs.tmin - labs.hadm_id.map(t0_map)) / 60.0
vits["hr"] = (vits.tmin - vits.hadm_id.map(t0_map)) / 60.0
labs = labs.groupby(["hadm_id", "fam", "hr"], as_index=False)["val"].median()
vits = vits.groupby(["hadm_id", "fam", "hr"], as_index=False)["val"].median()
assert labs.duplicated(["hadm_id", "fam", "hr"]).sum() == 0, "Duplicate (hadm_id, fam, hr) in Jinhua labs!"
assert vits.duplicated(["hadm_id", "fam", "hr"]).sum() == 0, "Duplicate (hadm_id, fam, hr) in Jinhua vitals!"

coh.to_parquet(OUT / "jinhua_v2_cohort.parquet", index=False)
labs[["hadm_id", "fam", "hr", "val"]].to_parquet(OUT / "jinhua_v2_labs.parquet", index=False)
vits[["hadm_id", "fam", "hr", "val"]].to_parquet(OUT / "jinhua_v2_vitals.parquet", index=False)
meds_df[["hadm_id", "fam", "st_hr", "et_hr"]].to_parquet(OUT / "jinhua_v2_meds.parquet", index=False)
vent_df[["hadm_id", "st_hr", "et_hr"]].to_parquet(OUT / "jinhua_v2_vent.parquet", index=False)
rrt_df[["hadm_id", "hr", "order_content"]].to_parquet(OUT / "jinhua_v2_rrt.parquet", index=False)
osmo_bol_df.to_parquet(OUT / "jinhua_v2_osmo_boluses.parquet", index=False)
if (OUT / "_tmp_jinhua_hadms.parquet").exists():
    (OUT / "_tmp_jinhua_hadms.parquet").unlink()

ext_rep = {
    "date": "2026-12-11",
    "elapsed_sec": round(time.time() - t0_all, 1),
    "adult_abi_all": int(len(coh_raw)),
    "adult_abi_with_icu": int(len(coh_with_icu)),
    "icu_los_ge_24h": int(len(coh)),
    "unique_patients_los_ge_24h": int(coh.subject_id.nunique()),
    "icu_source_counts": coh.icu_source.value_counts().to_dict(),
    "lab_rows": int(len(labs)),
    "vital_rows": int(len(vits)),
    "med_rows": int(len(meds_df)),
    "vent_rows": int(len(vent_df)),
    "rrt_stays": int(rrt_df.hadm_id.nunique()),
    "osmo_bolus_events": int(len(osmo_bol_df)),
    "lab_medians_us_units": {k: round(float(v), 3) for k, v in lab_meds.items()},
    "vital_medians": {k: round(float(v), 3) for k, v in vit_meds.items()},
}
with open(OUT / "rb01a_jinhua_extract_report.json", "w", encoding="utf-8") as fh:
    json.dump(ext_rep, fh, ensure_ascii=False, indent=2)
print("SAVED rb01a clean series:", json.dumps({k: ext_rep[k] for k in ("adult_abi_all", "icu_los_ge_24h", "unique_patients_los_ge_24h", "rrt_stays")}, indent=2), flush=True)

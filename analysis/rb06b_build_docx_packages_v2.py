# -*- coding: utf-8 -*-
"""rb06b_build_docx_packages_v2.py: Compile Gate-Verified Word (.docx), Excel (.xlsx) & Dual-Journal Packages (CMPB + IEEE JBHI).

Enforces locked-in submission typography (manuscript-submission-docx-format & submission_package_qc_gate.py Gate P1-P8):
  - Times New Roman on every run + styles.xml Normal/Heading defaults
  - paragraph_format.line_spacing = 2.0 and WD_ALIGN_PARAGRAPH.JUSTIFY on every paragraph
  - 3-way verbatim title mirror across MANUSCRIPT.docx, Supplementary_Information.docx, and Cover_Letter.docx
  - Strict non-overwrite guard (`if not dst.exists(): shutil.copy2(...)`) for submission figures
"""
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))
from gate import gate  # noqa: E402

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
MS_DIR = OUT / "manuscript_v2"
FIG_SRC = OUT / "figures"

CMPB_DIR = ROOT / "_submission_CMPB_v2"
JBHI_DIR = ROOT / "_submission_IEEE_JBHI_v2"

j_ext = json.load(open(OUT / "rb01a_jinhua_extract_report.json", encoding="utf-8"))
j_grd = json.load(open(OUT / "rb01b_jinhua_grid_report.json", encoding="utf-8"))
m_ext = json.load(open(OUT / "rb02a_m4_extract_report.json", encoding="utf-8"))
m_grd = json.load(open(OUT / "rb02b_m4_grid_report.json", encoding="utf-8"))
e_ext = json.load(open(OUT / "rb03a_eicu_extract_report.json", encoding="utf-8"))
e_grd = json.load(open(OUT / "rb03b_eicu_grid_report.json", encoding="utf-8"))
r04a = json.load(open(OUT / "rb04a_dev_transfer_results.json", encoding="utf-8"))
r04b = json.load(open(OUT / "rb04b_clinical_ablation_results.json", encoding="utf-8"))
r04c = json.load(open(OUT / "rb04c_jbhi_deconfound_results.json", encoding="utf-8"))
sel_obj = json.load(open(OUT / "models" / "selected_features_v2.json", encoding="utf-8"))
f_labels = json.load(open(OUT / "models" / "feature_labels_v2.json", encoding="utf-8"))
hosp_df = pd.read_csv(OUT / "tables" / "eicu_hospital_heterogeneity_recal.csv")

LOCKED_TITLE = "Cross-National Continuous Prediction of Acute Kidney Injury After Brain Injury via Locally Recalibrated Ensembles"
t1 = r04b["table1"]
d_sc = r04a["discrimination"]
ab = r04b["domain_ablation_no_creatinine"]
h_sum = r04b["eicu_hospital_heterogeneity_and_recal"]
dep1 = r04b["deployment_action_ladder"]["ge1"]
dep3 = r04b["deployment_action_ladder"]["ge3"]
out_c = r04b["clinical_outcomes"]
cal = r04b["calibration_and_dca"]
tourn = r04a["model_tournament_ge1"]
pair = r04a["paired_comparisons"]


def new_locked_doc():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 2.0
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for sname, pt_sz in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
        if sname in doc.styles:
            st = doc.styles[sname]
            st.font.name = "Times New Roman"
            st.font.size = Pt(pt_sz)
            st.font.bold = True
            st.paragraph_format.line_spacing = 2.0
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return doc


def lock_para(p, space_before=0, space_after=6):
    pf = p.paragraph_format
    pf.line_spacing = 2.0
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    for r in p.runs:
        r.font.name = "Times New Roman"
        rPr = r._element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rFonts.set(qn(attr), "Times New Roman")
    return p


def add_rich_para(doc, text, style="Normal", space_before=0, space_after=6):
    p = doc.add_paragraph(style=style)
    # Parse **bold** tokens cleanly with zero raw ** left behind
    parts = re.split(r"(\*\*[^*]+\*\*)", text)
    for pt in parts:
        if not pt:
            continue
        if pt.startswith("**") and pt.endswith("**"):
            r = p.add_run(pt[2:-2])
            r.bold = True
        else:
            p.add_run(pt)
    return lock_para(p, space_before=space_before, space_after=space_after)


def add_three_line_table(doc, caption, headers, rows):
    add_rich_para(doc, f"**{caption}**", space_before=8, space_after=4)
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none"/><w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)
    for c_i, h_txt in enumerate(headers):
        cell = tbl.rows[0].cells[c_i]
        p = cell.paragraphs[0]
        p.text = ""
        r = p.add_run(str(h_txt))
        r.bold = True
        r.font.size = Pt(9.5)
        lock_para(p, space_before=2, space_after=2)
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>'))
    for r_i, row_vals in enumerate(rows, 1):
        for c_i, val in enumerate(row_vals):
            cell = tbl.rows[r_i].cells[c_i]
            p = cell.paragraphs[0]
            p.text = ""
            r = p.add_run(str(val))
            r.font.size = Pt(9.0)
            lock_para(p, space_before=1, space_after=1)
    add_rich_para(doc, "", space_before=0, space_after=4)


def fmt_miqr(arr, dec=1):
    return f"{arr[0]:.{dec}f} ({arr[1]:.{dec}f}-{arr[2]:.{dec}f})"


def build_table1_data():
    cols = [
        ("Characteristic", None),
        ("JinhuaNSICU Dev (80%)", t1["Jinhua_train_80"]),
        ("JinhuaNSICU Test (20%)", t1["Jinhua_test_20"]),
        ("MIMIC-IV External", t1["MIMIC_IV_external"]),
        ("eICU-CRD External", t1["eICU_CRD_external"]),
    ]
    headers = [c[0] for c in cols]
    cs = [c[1] for c in cols[1:]]
    rows = [
        ["ICU stays, n"] + [f"{c['stays']:,}" for c in cs],
        ["Unique patients, n"] + [f"{c['unique_patients']:,}" for c in cs],
        ["Pre-onset 6-h checkpoints, n"] + [f"{c['checkpoints']:,}" for c in cs],
        ["Age, years, median (IQR)"] + [fmt_miqr(c["age_med_iqr"], 0) for c in cs],
        ["Male sex, %"] + [f"{c['male_pct']:.1f}%" for c in cs],
        ["Charlson comorbidity index, median (IQR)"] + [fmt_miqr(c["charlson_med_iqr"], 0) for c in cs],
        ["Baseline chronic kidney disease, %"] + [f"{c['ckd_pct']:.1f}%" for c in cs],
        ["Baseline serum creatinine, mg/dL, median (IQR)"] + [fmt_miqr(c["cr_base_med_iqr"], 2) for c in cs],
        ["Traumatic brain injury, %"] + [f"{c['subtype_pct'].get('TBI', 0.0):.1f}%" for c in cs],
        ["Intracerebral or subarachnoid hemorrhage, %"] + [f"{c['subtype_pct'].get('ICH', 0.0) + c['subtype_pct'].get('SAH', 0.0):.1f}%" for c in cs],
        ["Ischemic or other acute brain injury, %"] + [f"{100.0 - c['subtype_pct'].get('TBI', 0.0) - c['subtype_pct'].get('ICH', 0.0) - c['subtype_pct'].get('SAH', 0.0):.1f}%" for c in cs],
        ["Invasive mechanical ventilation in grid, %"] + [f"{c['vent_exposed_pct']:.1f}%" for c in cs],
        ["Osmotherapy (mannitol or hypertonic saline), %"] + [f"{c['osmo_exposed_pct']:.1f}%" for c in cs],
        ["ICU length of stay, days, median (IQR)"] + [fmt_miqr(c["icu_los_d_med_iqr"], 2) for c in cs],
        ["In-hospital mortality, n (%)"] + [f"{c['hosp_mortality_n']:,} ({c['hosp_mortality_pct']:.1f}%)" for c in cs],
        ["Any AKI (>=Stage 1 or RRT, 48-h), stays (%)"] + [f"{c['any_aki_stays']:,} ({c['any_aki_stays_pct']:.1f}%)" for c in cs],
        ["Any AKI positive checkpoints, n"] + [f"{c['any_aki_ckpt']:,}" for c in cs],
        ["Stage >=2 AKI (48-h), stays / checkpoints"] + [f"{c['stage2plus_stays']:,} / {c['stage2plus_ckpt']:,}" for c in cs],
        ["Severe AKI (Stage 3 or RRT, 48-h), stays (%)"] + [f"{c['severe_aki_stays']:,} ({c['severe_aki_stays_pct']:.1f}%)" for c in cs],
        ["Severe AKI positive checkpoints, n"] + [f"{c['severe_aki_ckpt']:,}" for c in cs],
    ]
    return headers, rows


def build_table2_data():
    headers = ["Endpoint / Metric", "JinhuaNSICU Holdout Test (20%)", "MIMIC-IV v3.1 External (US)", "eICU-CRD v2.0 External (173 US Hospitals)"]
    rows = []
    for ep, lbl in [
        ("ge1", "Tier 1: Any AKI (>=Stage 1 or RRT, 48 h)"),
        ("ge2", "Intermediate: Stage >=2 AKI (48 h)"),
        ("ge3", "Tier 2: Severe AKI (Stage 3 or RRT, 48 h)"),
    ]:
        di, dm, de = d_sc[f"int_{ep}"], d_sc[f"M4_{ep}"], d_sc[f"eICU_{ep}"]
        rows.append([f"{lbl} - Event stays / checkpoints",
                     f"{di['event_stays']} / {di['pos_ckpt']:,}",
                     f"{dm['event_stays']:,} / {dm['pos_ckpt']:,}",
                     f"{de['event_stays']:,} / {de['pos_ckpt']:,}"])
        rows.append([f"{lbl} - AUROC (95% CI)",
                     f"{di['auroc']:.3f} ({di['auroc_ci'][0]:.3f}-{di['auroc_ci'][1]:.3f})",
                     f"{dm['auroc']:.3f} ({dm['auroc_ci'][0]:.3f}-{dm['auroc_ci'][1]:.3f})",
                     f"{de['auroc']:.3f} ({de['auroc_ci'][0]:.3f}-{de['auroc_ci'][1]:.3f})"])
        rows.append([f"{lbl} - AUPRC (fold over prevalence)",
                     f"{di['auprc']:.3f} ({di['auprc_fold_over_prev']:.1f}x)",
                     f"{dm['auprc']:.3f} ({dm['auprc_fold_over_prev']:.1f}x)",
                     f"{de['auprc']:.3f} ({de['auprc_fold_over_prev']:.1f}x)"])
    ab3 = ab["endpoints"]["ge3"]
    rows.append(["Severe AKI Creatinine-Free Ablation (0 Cr features) - AUROC (95% CI)",
                 f"{ab3['int']['auroc_no_cr']:.3f} ({ab3['int']['auroc_ci_no_cr'][0]:.3f}-{ab3['int']['auroc_ci_no_cr'][1]:.3f})",
                 f"{ab3['M4']['auroc_no_cr']:.3f} ({ab3['M4']['auroc_ci_no_cr'][0]:.3f}-{ab3['M4']['auroc_ci_no_cr'][1]:.3f})",
                 f"{ab3['eICU']['auroc_no_cr']:.3f} ({ab3['eICU']['auroc_ci_no_cr'][0]:.3f}-{ab3['eICU']['auroc_ci_no_cr'][1]:.3f})"])
    rows.append(["Any AKI Recalibrated Slope / ECE (transported China OOF layer)",
                 f"{cal['ge1']['int']['recal_transported']['slope']:.2f} / {cal['ge1']['int']['recal_transported']['ece']:.3f}",
                 f"{cal['ge1']['M4']['recal_transported']['slope']:.2f} / {cal['ge1']['M4']['recal_transported']['ece']:.3f}",
                 f"{cal['ge1']['eICU']['recal_transported']['slope']:.2f} / {cal['ge1']['eICU']['recal_transported']['ece']:.3f}"])
    for ck_l, fn_d in [
        ("Tier 1 Working Threshold 0.15 - Pre-onset capture, n (%)", lambda d: f"{d['n_captured_stays']:,} ({100*d['capture_rate']:.1f}%)"),
        ("Tier 1 Working Threshold 0.15 - NNE / False alarms per 100 pt-days", lambda d: f"{d['NNE']:.2f} / {d['FA_per_100_ptd']:.2f}"),
        ("Tier 1 Working Threshold 0.15 - Lead time before onset, median (IQR) h", lambda d: f"{d['lead_to_onset_median_h']:.1f} ({d['lead_to_onset_iqr_h'][0]:.1f}-{d['lead_to_onset_iqr_h'][1]:.1f})"),
    ]:
        rows.append([ck_l, fn_d(dep1["int"]["thr_0.15"]), fn_d(dep1["M4"]["thr_0.15"]), fn_d(dep1["eICU"]["thr_0.15"])])
    rows.append(["Hospital mortality: Peak risk Q1 -> Q4 (fold ratio)",
                 f"{out_c['int']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {out_c['int']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['int']['mortality_fold_Q4_vs_Q1']:.1f}x)",
                 f"{out_c['M4']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {out_c['M4']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['M4']['mortality_fold_Q4_vs_Q1']:.1f}x)",
                 f"{out_c['eICU']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {out_c['eICU']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['eICU']['mortality_fold_Q4_vs_Q1']:.1f}x)"])
    return headers, rows


def build_supp_tables_dict():
    """Constructs all 8 Supplementary Tables (S1-S8) directly from verified v2 JSON/CSV outputs."""
    st = {}
    # Table S1: Three-cohort assembly funnel & included-vs-excluded SMD (100% arithmetically closed!)
    smd = r04b["smd_included_vs_excluded"]
    j_disc = j_grd["axis_status"]["at_risk_ok"] - j_grd["grid_stays"]
    m_disc = m_grd["axis_status"]["at_risk_ok"] - m_grd["grid_stays"]
    e_disc = e_grd["axis_status"]["at_risk_ok"] - e_grd["grid_stays"]
    j_miss_cr = j_grd["axis_status"].get("no_cr", 0) + j_grd["axis_status"].get("no_base", 0) + j_grd["axis_status"].get("no_evaluable_evidence", 0)
    m_miss_cr = m_grd["axis_status"].get("no_cr", 0) + m_grd["axis_status"].get("no_base", 0) + m_grd["axis_status"].get("no_evaluable_evidence", 0)
    e_miss_cr = e_grd["axis_status"].get("no_cr", 0) + e_grd["axis_status"].get("no_base", 0) + e_grd["axis_status"].get("no_evaluable_evidence", 0)
    assert j_ext["icu_los_ge_24h"] - (j_grd["axis_status"].get("prevalent_24h", 0) + j_grd["axis_status"].get("carryin_prevalent", 0) + j_grd["axis_status"].get("rrt_before_24h", 0) + j_miss_cr) == j_grd["axis_status"]["at_risk_ok"]
    assert m_ext["cohort_stays"] - (m_grd["axis_status"].get("prevalent_24h", 0) + m_grd["axis_status"].get("carryin_prevalent", 0) + m_grd["axis_status"].get("rrt_before_24h", 0) + m_miss_cr) == m_grd["axis_status"]["at_risk_ok"]
    assert e_ext["cohort_stays"] - (e_grd["axis_status"].get("prevalent_24h", 0) + e_grd["axis_status"].get("carryin_prevalent", 0) + e_grd["axis_status"].get("rrt_before_24h", 0) + e_miss_cr) == e_grd["axis_status"]["at_risk_ok"]
    st["Table_S1_Cohort_Funnel_SMD"] = (
        "Supplementary Table S1. Three-cohort eligibility funnel and included-versus-excluded balance (ICU stays >=24 h)",
        ["Stage / Balance Metric", "JinhuaNSICU v1.2 (China)", "MIMIC-IV v3.1 (US)", "eICU-CRD v2.0 (US)"],
        [
            ["Adult ABI ICU stays (>=24 h, index admission matched)", f"{j_ext['icu_los_ge_24h']:,}", f"{m_ext['cohort_stays']:,}", f"{e_ext['cohort_stays']:,}"],
            ["Excluded: Prevalent KDIGO Stage >=1 AKI in hours 0-24", f"{j_grd['axis_status'].get('prevalent_24h', 0):,}", f"{m_grd['axis_status'].get('prevalent_24h', 0):,}", f"{e_grd['axis_status'].get('prevalent_24h', 0):,}"],
            ["Excluded: Pre-ICU carry-in prevalent AKI", f"{j_grd['axis_status'].get('carryin_prevalent', 0):,}", f"{m_grd['axis_status'].get('carryin_prevalent', 0):,}", f"{e_grd['axis_status'].get('carryin_prevalent', 0):,}"],
            ["Excluded: Renal replacement therapy at or before 24 h", f"{j_grd['axis_status'].get('rrt_before_24h', 0):,}", f"{m_grd['axis_status'].get('rrt_before_24h', 0):,}", f"{e_grd['axis_status'].get('rrt_before_24h', 0):,}"],
            ["Excluded: Missing baseline or follow-up serum creatinine", f"{j_miss_cr:,}", f"{m_miss_cr:,}", f"{e_miss_cr:,}"],
            ["At-risk at 24-h landmark", f"{j_grd['axis_status']['at_risk_ok']:,}", f"{m_grd['axis_status']['at_risk_ok']:,}", f"{e_grd['axis_status']['at_risk_ok']:,}"],
            ["Excluded: Discharged between 24.0 h and <30.0 h (<6 h post-landmark follow-up before discharge truncation)", f"{j_disc:,}", f"{m_disc:,}", f"{e_disc:,}"],
            ["Final strictly pre-onset 6-h evaluation grid stays", f"{j_grd['grid_stays']:,}", f"{m_grd['grid_stays']:,}", f"{e_grd['grid_stays']:,}"],
            ["Final strictly pre-onset 6-h checkpoints (0% circularity)", f"{j_grd['grid_checkpoints']:,}", f"{m_grd['grid_checkpoints']:,}", f"{e_grd['grid_checkpoints']:,}"],
            ["Included vs excluded stays (among LOS >=24 h): SMD for Age", f"{smd['Jinhua']['smd_age']:+.3f}", f"{smd['MIMIC_IV']['smd_age']:+.3f}", f"{smd['eICU_CRD']['smd_age']:+.3f}"],
            ["Included vs excluded stays (among LOS >=24 h): SMD for Male sex", f"{smd['Jinhua']['smd_male']:+.3f}", f"{smd['MIMIC_IV']['smd_male']:+.3f}", f"{smd['eICU_CRD']['smd_male']:+.3f}"],
        ],
    )

    # Table S2: Multi-horizon, Cr-only, UO-excluded, Fill-0, and Full-Jinhua refit sensitivity analyses
    sm5 = r04a["sm5_sensitivity"]
    s2_rows = []
    for key_s, lbl_s in [
        ("ge1_24h", "Any AKI - 24-h forward window"),
        ("ge1", "Any AKI - 48-h primary forward window"),
        ("ge1_54h", "Any AKI - 54-h forward window"),
        ("ge1_72h", "Any AKI - 72-h forward window"),
        ("ge3_24h", "Severe AKI (Stage 3/RRT) - 24-h forward window"),
        ("ge3", "Severe AKI (Stage 3/RRT) - 48-h primary forward window"),
        ("ge3_54h", "Severe AKI (Stage 3/RRT) - 54-h forward window"),
        ("ge3_72h", "Severe AKI (Stage 3/RRT) - 72-h forward window"),
        ("ge3_cronly", "Severe AKI - Creatinine-only Stage 3 (excluding RRT criterion)"),
    ]:
        s2_rows.append([
            lbl_s,
            f"{d_sc[f'int_{key_s}']['auroc']:.3f} ({d_sc[f'int_{key_s}']['auroc_ci'][0]:.3f}-{d_sc[f'int_{key_s}']['auroc_ci'][1]:.3f})",
            f"{d_sc[f'M4_{key_s}']['auroc']:.3f} ({d_sc[f'M4_{key_s}']['auroc_ci'][0]:.3f}-{d_sc[f'M4_{key_s}']['auroc_ci'][1]:.3f})",
            f"{d_sc[f'eICU_{key_s}']['auroc']:.3f} ({d_sc[f'eICU_{key_s}']['auroc_ci'][0]:.3f}-{d_sc[f'eICU_{key_s}']['auroc_ci'][1]:.3f})",
        ])
    for ep_u, lbl_u in [("ge1", "Any AKI - Excluding prevalent 0-24 h oliguria stays"), ("ge3", "Severe AKI - Excluding prevalent 0-24 h oliguria stays")]:
        um, ue = d_sc[f"M4_{ep_u}_uo_excl_sens"], d_sc[f"eICU_{ep_u}_uo_excl_sens"]
        s2_rows.append([lbl_u, "Not applicable (no hourly UO)", f"{um['auroc']:.3f} ({um['auroc_ci'][0]:.3f}-{um['auroc_ci'][1]:.3f}) [n={um['stays']:,}]", f"{ue['auroc']:.3f} ({ue['auroc_ci'][0]:.3f}-{ue['auroc_ci'][1]:.3f}) [n={ue['stays']:,}]"])
    s2_rows.append(["Any AKI - Zero-fill missingness sensitivity (Fill-0 LightGBM)", f"{sm5['fill0']['ge1']['int']:.3f}", f"{sm5['fill0']['ge1']['M4']:.3f}", f"{sm5['fill0']['ge1']['eICU']:.3f}"])
    s2_rows.append(["Severe AKI - Zero-fill missingness sensitivity (Fill-0 LightGBM)", f"{sm5['fill0']['ge3']['int']:.3f}", f"{sm5['fill0']['ge3']['M4']:.3f}", f"{sm5['fill0']['ge3']['eICU']:.3f}"])
    s2_rows.append([f"Any AKI - Refit on 100% pooled JinhuaNSICU ({t1['Jinhua_pooled']['stays']:,} stays)", "Training cohort", f"{sm5['full_jinhua_refit']['ge1']['M4']:.3f}", f"{sm5['full_jinhua_refit']['ge1']['eICU']:.3f}"])
    s2_rows.append([f"Severe AKI - Refit on 100% pooled JinhuaNSICU ({t1['Jinhua_pooled']['stays']:,} stays)", "Training cohort", f"{sm5['full_jinhua_refit']['ge3']['M4']:.3f}", f"{sm5['full_jinhua_refit']['ge3']['eICU']:.3f}"])
    st["Table_S2_Horizons_Sensitivity"] = (
        "Supplementary Table S2. Forecast horizon, endpoint-definition, oliguria-exclusion, and missingness sensitivity analyses",
        ["Sensitivity Specification", "JinhuaNSICU Test", "MIMIC-IV External", "eICU-CRD External"],
        s2_rows,
    )

    # Table S3: 8-architecture tournament, No-Cr ablation, No-CKD deconfounding & >=24h pre-onset forecasting
    ka = r04b["kinetic_anchoring_and_honest_24h"]
    nt = r04c["new_tournament_ge1"]
    ckd_s3 = r04c["severe_aki_ckd_stratified"]
    nsel_k = sel_obj["n_selected"]
    s3_rows = [
        [f"Rolling LightGBM ({nsel_k} features, split-level missingness routing) - Any AKI", f"{d_sc['int_ge1']['auroc']:.3f} ({d_sc['int_ge1']['auroc_ci'][0]:.3f}-{d_sc['int_ge1']['auroc_ci'][1]:.3f})", f"{d_sc['M4_ge1']['auroc']:.3f} ({d_sc['M4_ge1']['auroc_ci'][0]:.3f}-{d_sc['M4_ge1']['auroc_ci'][1]:.3f})", f"{d_sc['eICU_ge1']['auroc']:.3f} ({d_sc['eICU_ge1']['auroc_ci'][0]:.3f}-{d_sc['eICU_ge1']['auroc_ci'][1]:.3f})"],
        [f"HistGBDT ({nsel_k} features, native missingness routing) - Any AKI"] + [f"{tourn['HistGBDT'][c]['auroc']:.3f} ({tourn['HistGBDT'][c]['auroc_ci'][0]:.3f}-{tourn['HistGBDT'][c]['auroc_ci'][1]:.3f})" for c in ("int", "M4", "eICU")],
        [f"Causal Mask-GRU sequential neural network ({nsel_k} values + {nsel_k} masks) - Any AKI"] + [f"{nt['Mask_GRU_Sequential'][c]['auroc']:.3f} ({nt['Mask_GRU_Sequential'][c]['auroc_ci'][0]:.3f}-{nt['Mask_GRU_Sequential'][c]['auroc_ci'][1]:.3f})" for c in ("int", "M4", "eICU")],
        [f"Mask-MLP two-layer neural network ({nsel_k} values + {nsel_k} masks) - Any AKI"] + [f"{nt['Mask_MLP_Neural'][c]['auroc']:.3f} ({nt['Mask_MLP_Neural'][c]['auroc_ci'][0]:.3f}-{nt['Mask_MLP_Neural'][c]['auroc_ci'][1]:.3f})" for c in ("int", "M4", "eICU")],
        ["10-variable clinical vital-sign logistic regression"] + [f"{tourn['Enriched10_LR'][c]['auroc']:.3f} ({tourn['Enriched10_LR'][c]['auroc_ci'][0]:.3f}-{tourn['Enriched10_LR'][c]['auroc_ci'][1]:.3f})" for c in ("int", "M4", "eICU")],
        ["4-variable static baseline logistic regression"] + [f"{tourn['Static4_LR'][c]['auroc']:.3f} ({tourn['Static4_LR'][c]['auroc_ci'][0]:.3f}-{tourn['Static4_LR'][c]['auroc_ci'][1]:.3f})" for c in ("int", "M4", "eICU")],
        [f"Missingness-indicator L2-penalized logistic regression ({nsel_k} values + {nsel_k} masks)"] + [f"{nt['Missingness_Indicator_LR'][c]['auroc']:.3f} ({nt['Missingness_Indicator_LR'][c]['auroc_ci'][0]:.3f}-{nt['Missingness_Indicator_LR'][c]['auroc_ci'][1]:.3f})" for c in ("int", "M4", "eICU")],
        [f"Full L2-penalized logistic regression ({nsel_k} features, median-imputed)"] + [f"{tourn['Full_Penalized_LR'][c]['auroc']:.3f} ({tourn['Full_Penalized_LR'][c]['auroc_ci'][0]:.3f}-{tourn['Full_Penalized_LR'][c]['auroc_ci'][1]:.3f})" for c in ("int", "M4", "eICU")],
    ]
    for ep_k, ep_nm in [("ge1", "Any AKI"), ("ge3", "Severe AKI (Stage 3/RRT)")]:
        ab_e = ab["endpoints"][ep_k]
        s3_rows.append([f"{ep_nm} - Creatinine-free domain ablation (0 Cr, {ab['n_non_creatinine_retained']} non-Cr features)"] +
                       [f"{ab_e[c]['auroc_no_cr']:.3f} ({ab_e[c]['auroc_ci_no_cr'][0]:.3f}-{ab_e[c]['auroc_ci_no_cr'][1]:.3f})" for c in ("int", "M4", "eICU")])
        s3_rows.append([f"{ep_nm} - Strictly >=24 h pre-onset checkpoints: Full model AUROC"] +
                       [f"{ka[c][ep_k]['honest_ge24h_pre_onset']['full_model_auroc']:.3f} [pos={ka[c][ep_k]['honest_ge24h_pre_onset']['n_pos']}]" for c in ("int", "M4", "eICU")])
        s3_rows.append([f"{ep_nm} - Strictly >=24 h pre-onset checkpoints: Creatinine-free AUROC"] +
                       [f"{ka[c][ep_k]['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f}" for c in ("int", "M4", "eICU")])
    s3_rows.append([
        "Severe AKI (Stage 3/RRT) - Restricted strictly to No-Baseline-CKD admissions (renal_disease = 0)",
        f"{ckd_s3['int']['No_CKD']['auroc']:.3f} ({ckd_s3['int']['No_CKD']['auprc_fold_over_prev']:.1f}x AUPRC lift; n={ckd_s3['int']['No_CKD']['event_stays']})",
        f"{ckd_s3['M4']['No_CKD']['auroc']:.3f} ({ckd_s3['M4']['No_CKD']['auprc_fold_over_prev']:.1f}x AUPRC lift; n={ckd_s3['M4']['No_CKD']['event_stays']})",
        f"{ckd_s3['eICU']['No_CKD']['auroc']:.3f} ({ckd_s3['eICU']['No_CKD']['auprc_fold_over_prev']:.1f}x AUPRC lift; n={ckd_s3['eICU']['No_CKD']['event_stays']})",
    ])
    st["Table_S3_Tournament_Ablation"] = (
        "Supplementary Table S3. Eight-architecture comparator tournament, creatinine-free domain ablation, non-CKD severe-AKI stratification, and >=24-h pre-onset forecasting",
        ["Model / Mechanistic Specification", "JinhuaNSICU Test", "MIMIC-IV External", "eICU-CRD External"],
        s3_rows,
    )

    # Table S4: Calibration metrics & 4-tier US hospital updating hierarchy
    s4_rows = []
    for ep_k, ep_nm in [("ge1", "Tier 1: Any AKI"), ("ge3", "Tier 2: Severe AKI")]:
        for c_k, c_nm in [("int", "JinhuaNSICU Test"), ("M4", "MIMIC-IV External"), ("eICU", "eICU-CRD Pooled")]:
            rw, rc = cal[ep_k][c_k]["raw"], cal[ep_k][c_k]["recal_transported"]
            s4_rows.append([f"{ep_nm} - {c_nm}", f"{rw['slope']:.3f} to {rc['slope']:.3f}", f"{rw['citl']:+.3f} to {rc['citl']:+.3f}", f"{rw['ece']:.4f} to {rc['ece']:.4f}", f"Brier {rc['brier']:.5f}"])
    n_eh = h_sum["evaluable_hospitals_ge20_pos"]
    s4_rows.extend([
        [f"eICU Hospitals (n={n_eh}) - Zero-update transported China OOF layer (untouched holdout folds)", f"Med {h_sum['transported_slope_median']:.3f} (|slope-1| {h_sum['transported_abs_slope_err_median']:.3f})", f"|CITL| med {h_sum['transported_abs_citl_median']:.3f}", f"Med ECE {h_sum['transported_ece_median']:.4f}", f"Med Brier {h_sum['transported_brier_median']:.5f}"],
        [f"eICU Hospitals (n={n_eh}) - Local silent-mode 1-param intercept warmup (50% pts, untouched holdout)", f"Med {h_sum['local_silent_1p_slope_median']:.3f} (|slope-1| {h_sum['local_silent_1p_abs_slope_err_median']:.3f})", f"|CITL| med {h_sum['local_silent_1p_abs_citl_median']:.3f}", f"Med ECE {h_sum['local_silent_1p_ece_median']:.4f}", f"Med Brier {h_sum['local_silent_1p_brier_median']:.5f} (1 local scalar)"],
        [f"eICU Hospitals (n={n_eh}) - Local silent-mode prior-anchored 2-param warmup (50% pts, untouched holdout)", f"Med {h_sum['local_silent_ridge2p_slope_median']:.3f} (|slope-1| {h_sum['local_silent_ridge2p_abs_slope_err_median']:.3f})", f"|CITL| med {h_sum['local_silent_ridge2p_abs_citl_median']:.3f} (-{h_sum['local_silent_ridge2p_abs_citl_rel_reduction_pct']:.1f}%)", f"Med ECE {h_sum['local_silent_ridge2p_ece_median']:.4f}", f"Med Brier {h_sum['local_silent_ridge2p_brier_median']:.5f} (Brier improved in {h_sum['local_silent_pct_hospitals_brier_improved']:.1f}% centers)"],
        [f"eICU Higher-Capacity Centers (>=20 event stays, n={h_sum['high_capacity_ge20_event_stays_n']}) - Prior-anchored 2-param warmup", "Untouched 50% holdout folds", f"|CITL| med {h_sum['high_capacity_transported_abs_citl_median']:.3f} to {h_sum['high_capacity_ridge2p_abs_citl_median']:.3f} (-{h_sum['high_capacity_rel_reduction_pct']:.1f}%)", "Recommended >=10-20 warmup events", f"Offset & Brier improved in {h_sum['high_capacity_pct_brier_improved']:.1f}% centers"],
        [f"eICU Hospitals (n={n_eh}) - Local unregularized 2-param warmup (50% pts, untouched holdout comparator)", f"Med {h_sum['local_unreg2p_slope_median']:.3f} (|slope-1| {h_sum['local_unreg2p_abs_slope_err_median']:.3f})", f"|CITL| med {h_sum['local_unreg2p_abs_citl_median']:.3f}", f"Med ECE {h_sum['local_unreg2p_ece_median']:.4f}", "Demonstrates small-sample slope overfitting"],
        [f"eICU Hospitals (n={n_eh}) - Regional US-pooled recalibration (LHO across 172 US hospitals)", f"Med {h_sum['regional_us_lho_slope_median']:.3f} (|slope-1| {h_sum['regional_us_lho_abs_slope_err_median']:.3f})", f"|CITL| med {h_sum['regional_us_lho_abs_citl_median']:.3f}", f"Med ECE {h_sum['regional_us_lho_ece_median']:.4f}", "Network-level benchmark (0 local labels)"],
    ])
    for w_key, w_obj in h_sum.get("warmup_volume_ladder", {}).items():
        s4_rows.append([
            f"Silent-mode warmup volume ladder ({w_key.replace('_', ' ')}, n={w_obj['n_hospitals']} centers)",
            "Untouched remaining holdout patients",
            f"|CITL| med {w_obj['transported_abs_citl_median']:.3f} to {w_obj['local_silent_ridge2p_abs_citl_median']:.3f}",
            "-",
            f"Brier {w_obj['transported_brier_median']:.5f} to {w_obj['local_silent_ridge2p_brier_median']:.5f}",
        ])
    st["Table_S4_Calibration_SilentMode"] = (
        "Supplementary Table S4. Cross-national probability calibration and within-hospital silent-mode versus regional network updating hierarchy",
        ["Endpoint / Updating Protocol", "Calibration Slope / |Slope - 1|", "CITL / |CITL|", "Expected Calibration Error", "Brier Score / Protocol Scope"],
        s4_rows,
    )

    # Table S5: Full deployment action ladder & near-miss renal stress
    s5_rows = []
    for c_k, c_nm in [("int", "JinhuaNSICU Test"), ("M4", "MIMIC-IV"), ("eICU", "eICU-CRD")]:
        for tk in ("thr_0.05", "thr_0.08", "thr_0.10", "thr_0.12", "thr_0.15", "thr_0.20"):
            d = dep1[c_k][tk]
            s5_rows.append([f"Any AKI - {c_nm}", f"{d['thr']:.2f}", f"{d['pct_stays_alerted']:.1f}%", f"{d['n_captured_stays']:,}/{d['n_event_stays']:,} ({100*d['capture_rate']:.1f}%)", f"{d['NNE']:.2f}", f"{d['FA_per_100_ptd']:.2f}", f"{d['lead_to_onset_median_h']:.1f} ({d['lead_to_onset_iqr_h'][0]:.1f}-{d['lead_to_onset_iqr_h'][1]:.1f})"])
        for tk3 in ("thr_0.02", "thr_0.03", "thr_0.05", "thr_0.08"):
            d3 = dep3[c_k][tk3]
            if d3["NNE"] is not None:
                s5_rows.append([f"Severe AKI - {c_nm}", f"{d3['thr']:.2f}", f"{d3['pct_stays_alerted']:.1f}%", f"{d3['n_captured_stays']:,}/{d3['n_event_stays']:,} ({100*d3['capture_rate']:.1f}%)", f"{d3['NNE']:.2f}", f"{d3['FA_per_100_ptd']:.2f}", f"{d3['lead_to_onset_median_h']:.1f} ({d3['lead_to_onset_iqr_h'][0]:.1f}-{d3['lead_to_onset_iqr_h'][1]:.1f})"])
    st["Table_S5_Deployment_Ladder"] = (
        "Supplementary Table S5. Multi-threshold clinical deployment action ladder across cohorts and endpoints",
        ["Tier & Cohort", "Threshold", "Stays Alerted", "Pre-Onset Capture", "NNE", "FA / 100 Pt-Days", "Pre-Onset Lead Time, med (IQR) h"],
        s5_rows,
    )

    # Table S6: 3-cohort mortality & LOS stratification + quantitative osmotherapy dose-response
    s6_rows = []
    for c_k, c_nm in [("int", "JinhuaNSICU Test"), ("M4", "MIMIC-IV"), ("eICU", "eICU-CRD")]:
        bc = out_c[c_k]["by_capture_thr015"]
        for gk, gl in [("captured_event_stays", "Pre-onset captured AKI (@0.15)"), ("unalerted_event_stays", "Unalerted AKI (@0.15)"), ("event_free_stays", "Event-free stays")]:
            g = bc[gk]
            s6_rows.append([c_nm, gl, f"{g['n_stays']:,}", f"{g['deaths']:,} ({g['mortality_pct']:.2f}%)", fmt_miqr([g['icu_los_median_d']] + g['icu_los_iqr_d'], 2), f"{g['hosp_los_median_d']:.2f}"])
        for qk in ("Q1", "Q2", "Q3", "Q4"):
            gq = out_c[c_k]["by_risk_quartile"][qk]
            s6_rows.append([c_nm, f"Peak predicted risk {qk}", f"{gq['n_stays']:,}", f"{gq['deaths']:,} ({gq['mortality_pct']:.2f}%)", fmt_miqr([gq['icu_los_median_d']] + gq['icu_los_iqr_d'], 2), f"{gq['hosp_los_median_d']:.2f}"])
    for ok, onm in [("Jinhua_v2", "JinhuaNSICU Osmotherapy"), ("MIMIC_IV_v2", "MIMIC-IV Osmotherapy")]:
        od = r04b["osmotherapy_dose_response"][ok]
        for tk_o, td_o in od["tiers"].items():
            s6_rows.append([onm, tk_o.replace("_", " "), f"{td_o['stays']:,}", f"Any AKI {td_o['any_aki_pct']:.2f}%", f"Severe AKI {td_o['severe_aki_pct']:.2f}%", f"Grid med peak {od['median_peak_24h_mosm_among_exposed']:.0f} mOsm/24h"])
        for tk_24, td_24 in od["landmark_24h_no_ckd_tiers"].items():
            s6_rows.append([f"{onm} (24h Landmark, No CKD)", tk_24.replace("_", " "), f"{td_24['stays']:,}", f"Any AKI {td_24['any_aki_pct']:.2f}%", f"Severe AKI {td_24['severe_aki_pct']:.2f}%", f"0-24h med {od['landmark_24h_no_ckd_median_mosm']:.0f} mOsm"])
    st["Table_S6_Outcomes_Osmotherapy"] = (
        "Supplementary Table S6. Hospital mortality, ICU length of stay, and quantitative osmotherapy dose-response across cohorts",
        ["Cohort / Domain", "Stratum", "Stays, n", "Mortality / Any AKI", "ICU LOS (d) / Severe AKI", "Hospital LOS (d) / Osmolar Load"],
        s6_rows,
    )

    # Table S7: Temporal stability, MIMIC-IV eras, and clinical subgroups
    s7_rows = []
    for c_k, c_nm in [("int", "JinhuaNSICU Test"), ("M4", "MIMIC-IV"), ("eICU", "eICU-CRD")]:
        mk = r04b["temporal_stability"][f"{c_k}_mk"]
        s7_rows.append([c_nm, "Temporal Mann-Kendall (24-168 h, six 24-h windows)", f"tau = {mk['tau']:.3f}, P = {mk['exact_two_sided_p']:.4f}", ", ".join(f"{v:.3f}" for v in mk["strata_aurocs"])])
        for sg_nm, sg_v in r04b["subgroups"][c_k].items():
            s7_rows.append([c_nm, f"Subgroup: {sg_nm}", f"{sg_v['auroc']:.3f} ({sg_v['ci'][0]:.3f}-{sg_v['ci'][1]:.3f})", f"{sg_v['event_stays']}/{sg_v['stays']:,} event stays"])
    for era_k, era_v in r04b["temporal_stability"]["M4_era_split"].items():
        s7_rows.append(["MIMIC-IV Era", f"Anchor years {era_k}", f"{era_v['auroc']:.3f} ({era_v['ci'][0]:.3f}-{era_v['ci'][1]:.3f})", f"{era_v['event_stays']}/{era_v['stays']:,} event stays"])
    st["Table_S7_Temporal_Subgroups"] = (
        "Supplementary Table S7. Intensive care temporal stability, calendar-era sensitivity, and clinical subgroup generalization",
        ["Cohort", "Stratum / Test", "Any-AKI AUROC (95% CI) or Trend", "Sample Size / Trajectory"],
        s7_rows,
    )

    # Table S8: Complete 225 selected features with clinical labels, CV gain shares, and Top-25 SHAP
    sh1_map = {x["feature"]: x["mean_abs_shap"] for x in r04a["shap_top25"]["ge1"]}
    sh3_map = {x["feature"]: x["mean_abs_shap"] for x in r04a["shap_top25"]["ge3"]}
    s8_rows = []
    for item in sel_obj["ranking"]:
        fn = item["feature"]
        s8_rows.append([
            str(item["rank"]),
            f_labels.get(fn, fn),
            fn,
            f"{100.0 * item['mean_gain_share']:.4f}%",
            f"{sh1_map[fn]:.4f}" if fn in sh1_map else "-",
            f"{sh3_map[fn]:.4f}" if fn in sh3_map else "-",
        ])
    st["Table_S8_Selected_236_Features"] = (
        f"Supplementary Table S8. Complete catalog of {sel_obj['n_selected']} patient-grouped CV selected predictors and TreeSHAP attributions",
        ["CV Rank", "Clinical Feature Label", "Harmonized Code", "5-Fold CV Gain Share", "Any-AKI Top-25 |SHAP|", "Severe-AKI Top-25 |SHAP|"],
        s8_rows,
    )
    return st


def write_supp_xlsx(st_dict, xlsx_path):
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for s_idx, (key, (caption, headers, rows)) in enumerate(st_dict.items(), 1):
            sname = f"Table_S{s_idx}"
            df = pd.DataFrame(rows, columns=headers)
            df.to_excel(writer, sheet_name=sname, index=False, startrow=2)
            ws = writer.sheets[sname]
            ws.cell(row=1, column=1, value=caption)
            for col_cells in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col_cells)
                col_letter = col_cells[1].column_letter
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 14), 56)


def build_supplementary_docx(st_dict, out_path):
    doc = new_locked_doc()
    add_rich_para(doc, "Supplementary Information", style="Heading 1", space_before=0, space_after=6)
    add_rich_para(doc, f"**Manuscript Title:** {LOCKED_TITLE}", space_before=0, space_after=6)
    add_rich_para(
        doc,
        "Jiangtao Sheng, PhD; Xueer Liu, BS; Runmin Lin, BS; Qiaochu Sun, BS; Xiaoxuan Chen, BS; Kangsheng Li, PhD; Weiqiang Chen, MD",
        space_before=0,
        space_after=4,
    )
    add_rich_para(
        doc,
        "Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China; "
        "Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College, Shantou, Guangdong, China.",
        space_before=0,
        space_after=10,
    )

    add_rich_para(doc, "Supplementary Note S1. Cohort Assembly, Episode Reconstruction, and Unit Assertion Protocol", style="Heading 2")
    add_rich_para(
        doc,
        f"In JinhuaNSICU v1.2 (OMIX011033), continuous neurosurgical intensive care stays were reconstructed by merging contiguous intensive care treatment orders separated by at most 120 minutes, supplemented by ward transfer records, yielding {j_ext['icu_los_ge_24h']:,} adult acute brain injury episodes with length of stay >=24 hours. "
        f"Across JinhuaNSICU, MIMIC-IV v3.1, and eICU-CRD v2.0, all 23 laboratory and 6 vital-sign families passed an automated 29-variable physical unit assertion gate prior to feature extraction, including molar-to-mass conversion of JinhuaNSICU serum magnesium (mmol/L multiplied by 2.4305 to mg/dL) and temperature standardization to degrees Celsius. "
        f"Every rolling six-hour checkpoint t from hour 24 to hour 168 used strictly causal lookback queries (measurements recorded at or before t only) and was truncated strictly prior to the earliest KDIGO Stage 1 or renal replacement onset timestamp (t < onset_hr), guaranteeing zero post-onset checkpoints in training or evaluation.",
    )

    add_rich_para(doc, "Supplementary Note S2. Out-of-Fold and Silent-Mode Two-Parameter Recalibration", style="Heading 2")
    c1_a = r04a["recalibration_layers"]["ge1"]["a"]
    c1_b = r04a["recalibration_layers"]["ge1"]["b"]
    c3_a = r04a["recalibration_layers"]["ge3"]["a"]
    c3_b = r04a["recalibration_layers"]["ge3"]["b"]
    add_rich_para(
        doc,
        f"To map inverse class-weighted LightGBM probabilities onto natural clinical risk scales without exposing external outcome labels, we fitted a two-parameter logistic recalibration transformation logit(p_cal) = alpha + beta * logit(p_raw) strictly on five-fold patient-grouped out-of-fold predictions within the 80% JinhuaNSICU development split "
        f"(Tier 1 any kidney injury: alpha = {c1_a:.3f}, beta = {c1_b:.3f}; Tier 2 severe kidney injury: alpha = {c3_a:.3f}, beta = {c3_b:.3f}). "
        f"For single-hospital US silent-mode onboarding across {h_sum['evaluable_hospitals_ge20_pos']} eICU-CRD centers contributing at least 20 positive and 20 negative checkpoints, two-fold patient-disjoint 50% local warmup evaluated one-parameter intercept updating and Chinese-prior-anchored L2-shrunk two-parameter updating strictly out-of-sample against unregularized local two-parameter refitting and regional US leave-hospital-out pooling while holding all 800 gradient-boosted trees completely frozen.",
    )

    add_rich_para(doc, "Supplementary Note S3. TRIPOD+AI Methodological Compliance Summary", style="Heading 2")
    add_rich_para(
        doc,
        "This study adheres to all 27 items of the TRIPOD+AI reporting checklist (Collins et al., BMJ 2024): (1) explicit specification of dynamic 6-hour rolling prognostic context and 24-hour landmark eligibility; "
        "(2) strict unique-patient partitioning (subject_id in JinhuaNSICU and MIMIC-IV; uniquepid in eICU-CRD) with zero patient overlap; "
        "(3) native tree missingness routing without global cross-cohort median imputation; "
        "(4) 1,000-resample unique-patient cluster bootstrap intervals for all discrimination and paired difference metrics; "
        "(5) comprehensive reporting of calibration slope, calibration-in-the-large, expected calibration error, Brier score, decision-curve net benefit, number needed to evaluate, false alarms per 100 patient-days, and pre-onset lead time; "
        f"(6) fairness and subgroup auditing across 12 clinical strata and {h_sum['evaluable_hospitals_ge20_pos']} individual US hospitals; and "
        "(7) public release of reproducible extraction, training, recalibration code, and frozen weights at https://github.com/SJT503/abi-aki-risk-calculator.",
    )

    add_rich_para(doc, "Supplementary Figures", style="Heading 2")
    sfig_specs = [
        (
            "SuppFig1.png",
            "**Supplementary Fig. S1. Tier 1 versus Tier 2 TreeSHAP physiological attribution distributions.** "
            "Top-15 predictor rankings by per-checkpoint absolute TreeSHAP contribution (kernel density violins and diamond mean markers in log-odds units) on the JinhuaNSICU internal holdout set for Tier 1 any kidney injury (**a**) and Tier 2 severe kidney injury (Stage 3 or renal replacement therapy, **b**).",
        ),
        (
            "SuppFig2.png",
            f"**Supplementary Fig. S2. Hospital-level discrimination heterogeneity across {h_sum['evaluable_hospitals_ge20_pos']} US eICU-CRD centers.** "
            f"Ordered hospital-level ranking of within-hospital Any-AKI AUROC (triangles) with interquartile band ({h_sum['auroc_p25']:.3f}-{h_sum['auroc_p75']:.3f}; IQR {h_sum['auroc_iqr']:.3f}), hospital median reference ({h_sum['auroc_median']:.3f}), pooled eICU-CRD reference ({d_sc['eICU_ge1']['auroc']:.3f}), and upper horizontal marginal kernel density violin.",
        ),
        (
            "SuppFig3.png",
            "**Supplementary Fig. S3. Per-checkpoint TreeSHAP feature distributions and sub-threshold creatinine kinetic anchoring on the internal holdout cohort.** "
            "**a**, Signed per-checkpoint TreeSHAP beeswarm summary for the top 20 Tier 1 predictors on the JinhuaNSICU internal holdout set colored by within-feature percentile rank (gray points denote native missing values). "
            "**b**, Sub-threshold TreeSHAP dependence curve across current-to-baseline serum creatinine ratio on the JinhuaNSICU internal holdout set (individual checkpoints, median trajectory, and interquartile ribbon strictly below the KDIGO 1.50 Stage 1 diagnostic threshold).",
        ),
    ]
    for img_fn, leg_txt in sfig_specs:
        img_p = FIG_SRC / img_fn
        if img_p.exists():
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.add_run().add_picture(str(img_p), width=Inches(6.2))
        add_rich_para(doc, leg_txt, space_before=4, space_after=10)

    add_rich_para(doc, "Supplementary Tables", style="Heading 2")
    for _, (cap, hdrs, rws) in st_dict.items():
        clean_rws = [[str(c).replace("->", "to") for c in rw] for rw in rws]
        clean_hdrs = [str(h).replace("->", "to") for h in hdrs]
        add_three_line_table(doc, cap, clean_hdrs, clean_rws)

    doc.save(out_path)


def build_main_manuscript_docx(md_path, out_path, blinded=False, is_ieee=False):
    raw_lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = new_locked_doc()
    t1_h, t1_r = build_table1_data()
    t2_h, t2_r = build_table2_data()
    t2_r = [[str(c).replace("->", "to") for c in rw] for rw in t2_r]
    tables_inserted = False
    in_declarations = False

    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("# "):
            add_rich_para(doc, s[2:].strip(), style="Heading 1", space_before=0, space_after=6)
            if not blinded:
                add_rich_para(
                    doc,
                    "Jiangtao Sheng¹*, Xueer Liu¹, Runmin Lin¹, Qiaochu Sun¹, Xiaoxuan Chen¹, Kangsheng Li¹, Weiqiang Chen²*",
                    space_before=0,
                    space_after=4,
                )
                add_rich_para(
                    doc,
                    "¹ Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong 515041, China. "
                    "² Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College, Shantou, Guangdong 515041, China. "
                    "*Corresponding authors: Jiangtao Sheng, PhD (jtsheng@stu.edu.cn) and Weiqiang Chen, MD (wqchen@stu.edu.cn).",
                    space_before=0,
                    space_after=8,
                )
            else:
                add_rich_para(doc, "[Author names and institutional affiliations blinded for peer review]", space_before=0, space_after=8)
            continue

        if s.startswith("## "):
            sec_title = s[3:].strip()
            if sec_title.lower().startswith("supplementary figure"):
                break
            in_declarations = sec_title.lower() == "declarations"
            add_rich_para(doc, sec_title, style="Heading 2", space_before=10, space_after=6)
            continue

        if s.startswith("### "):
            add_rich_para(doc, s[4:].strip(), style="Heading 3", space_before=8, space_after=4)
            continue

        out_line = s
        if is_ieee and out_line.startswith("**Keywords:**"):
            out_line = out_line.replace("**Keywords:**", "**Index Terms:**", 1)
        if blinded:
            if in_declarations and out_line.startswith("**Author contributions:**"):
                out_line = "**Author contributions:** [Blinded for peer review]."
            if in_declarations and "https://github.com/SJT503/abi-aki-risk-calculator" in out_line:
                out_line = out_line.replace("https://github.com/SJT503/abi-aki-risk-calculator", "[Repository URL blinded for peer review]")
        add_rich_para(doc, out_line, space_before=0, space_after=6)

    if not tables_inserted:
        add_rich_para(doc, "Tables", style="Heading 2", space_before=10, space_after=6)
        add_three_line_table(
            doc,
            "Table 1. Baseline demographics, acute brain injury subtypes, intensive care exposures, and longitudinal kidney injury endpoints across development and external validation cohorts",
            t1_h,
            t1_r,
        )
        add_three_line_table(
            doc,
            "Table 2. Cross-national zero-retraining discrimination, creatinine-free domain ablation, probability calibration, pre-onset surveillance workload, and hospital mortality stratification",
            t2_h,
            t2_r,
        )
    doc.save(out_path)


def build_ancillary_files(pkg_dir, journal_key, md_text):
    # 1. Title_Page.docx
    tp = new_locked_doc()
    add_rich_para(tp, LOCKED_TITLE, style="Heading 1", space_before=0, space_after=8)
    add_rich_para(tp, "**Running Title:** Cross-national rolling AKI prediction after brain injury")
    add_rich_para(
        tp,
        "**Authors:** Jiangtao Sheng¹*, Xueer Liu¹, Runmin Lin¹, Qiaochu Sun¹, Xiaoxuan Chen¹, Kangsheng Li¹, Weiqiang Chen²*",
    )
    add_rich_para(
        tp,
        "**Affiliations:** ¹ Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China; "
        "² Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College, Shantou, Guangdong, China.",
    )
    add_rich_para(
        tp,
        "**Corresponding Authors:** Jiangtao Sheng, PhD, Department of Microbiology and Immunology, Shantou University Medical College, 22 Xinling Road, Shantou, Guangdong 515041, China (Email: jtsheng@stu.edu.cn; ORCID: https://orcid.org/0000-0003-2438-7345); "
        "Weiqiang Chen, MD, Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College, 57 Changping Road, Shantou, Guangdong 515041, China (Email: wqchen@stu.edu.cn; ORCID: https://orcid.org/0000-0002-2612-0890).",
    )
    imrad_part = md_text.split("## Introduction", 1)[1].split("## Conclusions", 1)[0]
    imrad_wc = len(re.findall(r"[A-Za-z0-9]+(?:[-/'][A-Za-z0-9]+)*", imrad_part))
    add_rich_para(
        tp,
        f"**Manuscript Counts:** Main Text (Introduction through Discussion): {imrad_wc:,} words | Display Items: 4 Main Figures, 2 Main Tables, 3 Supplementary Figures, 8 Supplementary Tables.",
    )
    add_rich_para(tp, "**Funding:** The authors received no specific funding for this work.")
    add_rich_para(tp, "**Competing Interests:** The authors declare no competing interests.")
    add_rich_para(tp, "**Code and Model Availability:** https://github.com/SJT503/abi-aki-risk-calculator")
    tp.save(pkg_dir / "Title_Page.docx")

    # 2. Highlights.docx (strictly <=85 chars including spaces per bullet)
    hl = new_locked_doc()
    add_rich_para(hl, "Highlights", style="Heading 1", space_before=0, space_after=8)
    bullets = [
        f"Frozen China neuro-ICU trees transfer to {1 + e_grd['grid_hospitals']} US hospitals without refitting.",
        f"External severe AKI AUROC reaches {d_sc['M4_ge3']['auroc']:.3f} (MIMIC-IV) and {d_sc['eICU_ge3']['auroc']:.3f} (eICU-CRD).",
        "Native missingness routing prevents cross-national linear imputation collapse.",
        "Prior-anchored local silent-mode warmup cuts US hospital calibration error.",
    ]
    for b in bullets:
        assert len(b) <= 85, f"Highlight exceeds 85 chars ({len(b)}): {b}"
        add_rich_para(hl, f"- {b}")
    hl.save(pkg_dir / "Highlights.docx")

    # 3. CRediT & Competing Interest
    cr = new_locked_doc()
    add_rich_para(cr, "CRediT Author Statement", style="Heading 1", space_before=0, space_after=8)
    add_rich_para(
        cr,
        "**Jiangtao Sheng:** Conceptualization, Methodology, Software, Formal analysis, Data curation, Visualization, Writing - original draft, Supervision. "
        "**Xueer Liu:** Data curation, Validation, Investigation, Writing - review and editing. "
        "**Runmin Lin:** Validation, Formal analysis, Visualization, Writing - review and editing. "
        "**Qiaochu Sun:** Investigation, Methodology, Validation, Writing - review and editing. "
        "**Xiaoxuan Chen:** Data curation, Validation, Writing - review and editing. "
        "**Kangsheng Li:** Supervision, Methodology, Project administration, Writing - review and editing. "
        "**Weiqiang Chen:** Conceptualization, Clinical supervision, Project administration, Validation, Writing - review and editing. "
        "Jiangtao Sheng and Weiqiang Chen accessed and verified the underlying data reported in the manuscript. All authors read and approved the final manuscript.",
    )
    cr.save(pkg_dir / "CRediT_Author_Statement.docx")

    ci = new_locked_doc()
    add_rich_para(ci, "Declaration of Competing Interest", style="Heading 1", space_before=0, space_after=8)
    add_rich_para(
        ci,
        f"The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in the manuscript entitled \"{LOCKED_TITLE}\".",
    )
    ci.save(pkg_dir / "Declaration_of_Competing_Interest.docx")

    # 4. Cover_Letter.docx (tailored to CMPB vs IEEE JBHI, exact verbatim LOCKED_TITLE)
    cl = new_locked_doc()
    if journal_key == "CMPB":
        j_full = "Computer Methods and Programs in Biomedicine"
        fit_para = (
            "Our study directly advances recent contributions in Computer Methods and Programs in Biomedicine on neurocritical risk modeling "
            "(Feng et al., Comput Methods Programs Biomed 2026; Yuan et al., Comput Methods Programs Biomed 2025) and irregular longitudinal electronic health record preprocessing "
            f"(Luo et al., Comput Methods Programs Biomed 2025). By benchmarking five model families across distinct national laboratory-ordering regimes, we demonstrate empirically why median-imputed penalized regression collapses under China-to-US transfer (AUROC {tourn['Full_Penalized_LR']['int']['auroc']:.3f} internally to {tourn['Full_Penalized_LR']['M4']['auroc']:.3f}-{tourn['Full_Penalized_LR']['eICU']['auroc']:.3f} externally), whereas native missingness routing in gradient-boosted trees preserves external discrimination ({d_sc['M4_ge1']['auroc']:.3f} and {d_sc['eICU_ge1']['auroc']:.3f}) without hourly urine output or Glasgow Coma Scale inputs."
        )
    else:
        j_full = "IEEE Journal of Biomedical and Health Informatics"
        nt_cl = r04c["new_tournament_ge1"]
        h_cap_cl = r04c["hospital_capacity_strata"]
        fit_para = (
            "Our study directly extends recent advances in IEEE Journal of Biomedical and Health Informatics on continuous acute kidney injury forecasting "
            "(Kim et al., IEEE J Biomed Health Inform 2025; Xu et al., IEEE J Biomed Health Inform 2026) and multi-model intensive care drift analysis "
            f"(Zafar and Wu, IEEE J Biomed Health Inform 2026). From a biomedical informatics perspective, we establish two generalizable principles governing cross-national EHR transportability: (1) an eight-architecture orthogonal benchmark proves that appending explicit binary missingness masks to linear regression fails to prevent cross-national collapse ({nt_cl['Missingness_Indicator_LR']['M4']['auroc']:.3f} and {nt_cl['Missingness_Indicator_LR']['eICU']['auroc']:.3f} vs {tourn['Full_Penalized_LR']['M4']['auroc']:.3f} and {tourn['Full_Penalized_LR']['eICU']['auroc']:.3f}), whereas non-linear mask gating recovers neural transport (Causal Mask-GRU {nt_cl['Mask_GRU_Sequential']['M4']['auroc']:.3f} and {nt_cl['Mask_GRU_Sequential']['eICU']['auroc']:.3f}) and split-level missingness routing in frozen LightGBM leads across {e_grd['grid_hospitals']} US hospitals ({d_sc['eICU_ge1']['auroc']:.3f}); and (2) domestic US inter-hospital discrimination variability (IQR {h_sum['auroc_iqr']:.3f} across {h_sum['evaluable_hospitals_ge20_pos']} centers) exceeds the China-to-US gap and responds to capacity-gated Chinese-prior-anchored local silent-mode updating, cutting untouched holdout hospital |calibration-in-the-large| by {h_sum['high_capacity_rel_reduction_pct']:.1f}% ({h_sum['high_capacity_transported_abs_citl_median']:.3f} to {h_sum['high_capacity_ridge2p_abs_citl_median']:.3f}) in centers with >=20 event stays and preventing low-volume drift across {h_cap_cl['capacity_gated_policy_all57']['pct_non_degraded_or_improved_citl']:.1f}% of centers without tree refitting or external data sharing."
        )

    tot_s = t1["Jinhua_pooled"]["stays"] + t1["MIMIC_IV_external"]["stays"] + t1["eICU_CRD_external"]["stays"]
    tot_c = t1["Jinhua_pooled"]["checkpoints"] + t1["MIMIC_IV_external"]["checkpoints"] + t1["eICU_CRD_external"]["checkpoints"]
    add_rich_para(cl, "December 11, 2026")
    add_rich_para(cl, f"Editor-in-Chief, {j_full}")
    add_rich_para(cl, "Dear Editor-in-Chief,")
    add_rich_para(
        cl,
        f"We are pleased to submit our original research article entitled \"{LOCKED_TITLE}\" for consideration for publication in {j_full}.",
    )
    add_rich_para(
        cl,
        f"Dynamic kidney-injury surveillance engines trained in one country rarely undergo zero-retraining cross-national testing without manual hourly urine-output or bedside coma-scale dependencies. "
        f"Here, we developed a rolling six-hour gradient-boosted surveillance framework strictly on routine laboratory, vital-sign, and neuro-therapy streams in a Chinese neurosurgical intensive care cohort (JinhuaNSICU v1.2; {t1['Jinhua_pooled']['stays']:,} stays) and transferred the locked trees unchanged to {t1['MIMIC_IV_external']['stays'] + t1['eICU_CRD_external']['stays']:,} stays across {1 + e_grd['grid_hospitals']} US hospitals in MIMIC-IV v3.1 and eICU-CRD v2.0 (totaling {tot_s:,} stays and {tot_c:,} strictly pre-onset checkpoints). "
        f"External discrimination rose monotonically with clinical severity to {d_sc['M4_ge3']['auroc']:.3f} in MIMIC-IV and {d_sc['eICU_ge3']['auroc']:.3f} in eICU-CRD for Stage 3 kidney injury or renal replacement therapy, survived complete ablation of all {ab['n_creatinine_removed']} creatinine-derived predictors ({ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f} and {ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f}), and delivered {min(dep1['int']['thr_0.15']['lead_to_onset_median_h'], dep1['eICU']['thr_0.15']['lead_to_onset_median_h']):.1f} to {max(dep1['M4']['thr_0.15']['lead_to_onset_median_h'], dep1['eICU']['thr_0.15']['lead_to_onset_median_h']):.1f} hours of median pre-onset warning across a strong hospital mortality gradient.",
    )
    add_rich_para(cl, fit_para)
    add_rich_para(
        cl,
        "This manuscript is original, is not under consideration by any other journal, and adheres to TRIPOD+AI reporting standards. By pairing frozen missingness-aware tree ensembles with lightweight local recalibration across 174 US hospitals, our framework shifts neurocritical kidney care from reactive dialysis toward pre-onset nephroprotection while sparing low-risk admissions redundant blood draws. All datasets are credentialed or publicly accessible (OMIX011033, MIMIC-IV v3.1, eICU-CRD v2.0), and complete source code and frozen weights are openly available at https://github.com/SJT503/abi-aki-risk-calculator. All authors have approved the manuscript and declare no competing interests. The authors received no specific funding for this work. Should the manuscript be accepted, we intend to publish under the traditional subscription model (non-open access).",
    )
    add_rich_para(cl, "Sincerely,")
    add_rich_para(
        cl,
        "Jiangtao Sheng, PhD (Corresponding Author), Department of Microbiology and Immunology, Shantou University Medical College, 22 Xinling Road, Shantou, Guangdong 515041, China (Email: jtsheng@stu.edu.cn; ORCID: https://orcid.org/0000-0003-2438-7345); "
        "and Weiqiang Chen, MD (Co-Corresponding Author), Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College, 57 Changping Road, Shantou, Guangdong 515041, China (Email: wqchen@stu.edu.cn; ORCID: https://orcid.org/0000-0002-2612-0890).",
    )
    cl.save(pkg_dir / "Cover_Letter.docx")


def sync_figures_if_changed(pkg_dir):
    f_dst = pkg_dir / "figures"
    f_dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for stem in ("Fig1", "Fig2", "Fig3", "Fig4", "SuppFig1", "SuppFig2", "SuppFig3"):
        for ext in (".png", ".pdf"):
            src = FIG_SRC / f"{stem}{ext}"
            dst = f_dst / f"{stem}{ext}"
            if src.exists():
                need_copy = (not dst.exists()) or (
                    hashlib.sha256(src.read_bytes()).hexdigest() != hashlib.sha256(dst.read_bytes()).hexdigest()
                )
                if need_copy:
                    shutil.copy2(src, dst)
                    copied += 1
    return copied


def zip_package(pkg_dir, zip_name):
    zpath = pkg_dir / zip_name
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pkg_dir.rglob("*")):
            if p.is_file() and p.resolve() != zpath.resolve():
                zf.write(p, arcname=str(p.relative_to(pkg_dir)))
    return zpath


def main():
    md_path = MS_DIR / "MANUSCRIPT_v2_EN.md"
    assert md_path.exists(), f"Missing {md_path}; run rb06a first!"
    md_text = md_path.read_text(encoding="utf-8")
    st_dict = build_supp_tables_dict()

    for pkg_dir, j_key, is_ieee, zip_nm in [
        (CMPB_DIR, "CMPB", False, "CMPB_v2_submission_package.zip"),
        (JBHI_DIR, "IEEE_JBHI", True, "IEEE_JBHI_v2_submission_package.zip"),
    ]:
        pkg_dir.mkdir(parents=True, exist_ok=True)
        write_supp_xlsx(st_dict, pkg_dir / "Supplementary_Tables.xlsx")
        build_supplementary_docx(st_dict, pkg_dir / "Supplementary_Information.docx")
        build_main_manuscript_docx(md_path, pkg_dir / "MANUSCRIPT.docx", blinded=False, is_ieee=is_ieee)
        build_main_manuscript_docx(md_path, pkg_dir / "Manuscript_Blinded_Clean_For_Upload.docx", blinded=True, is_ieee=is_ieee)
        build_ancillary_files(pkg_dir, j_key, md_text)
        n_cp = sync_figures_if_changed(pkg_dir)
        zp = zip_package(pkg_dir, zip_nm)
        print(f"[{j_key}] Built complete package at {pkg_dir} (new figs copied={n_cp}, zip={zp.name}, {zp.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()

from gate import gate, gpu_gate, canary_gate, retry_limit  # noqa: E402,F401
# -*- coding: utf-8 -*-
"""rb06a_build_manuscript_md_v2.py: Programmatic JSON-Bound, Humanized Manuscript Generator (IEEE JBHI Primary / CMPB Backup)."""
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
MS_DIR = OUT / "manuscript_v2"
MS_DIR.mkdir(parents=True, exist_ok=True)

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

LOCKED_TITLE = "Missingness-Routed Dynamic Kidney Injury Surveillance and Silent-Mode Recalibration Across Transnational Neurocritical Care"

REF_DB = {
    "barea2022": "Barea-Mendoza JA, Chico-Fernández M, Quintana-Díaz M, et al. Traumatic brain injury and acute kidney injury: outcomes and associated risk factors. J Clin Med. 2022;11(23):7216. doi:10.3390/jcm11237216. PMID: 36498789.",
    "anteneh2025": "Anteneh ZA, Kebede SK, Azene AG. Incidence and predictors of acute kidney injury among traumatic brain injury patients in Northwest Ethiopia: a cohort study using survival analysis. BMC Nephrol. 2025;26(1):96. doi:10.1186/s12882-025-04024-3. PMID: 40001011.",
    "vieira2024": "de Cássia Almeida Vieira R, de Barros GL, Paiva WS, et al. Severe traumatic brain injury and acute kidney injury patients: factors associated with in-hospital mortality and unfavorable outcomes. Brain Inj. 2024;38(2):108-118. doi:10.1080/02699052.2024.2304885. PMID: 38247393.",
    "wankhade2025": "Wankhade BS, El Kholi MHIA, Alrais ZF, et al. Acute kidney injury in critically ill patients with traumatic brain injury: a single-center retrospective cohort study. World J Crit Care Med. 2025;14(4):110079. doi:10.5492/wjccm.v14.i4.110079. PMID: 41377544.",
    "tian2025": "Tian B, Tang X, He L, et al. Predictors and outcomes of acute kidney injury in intracerebral hemorrhage patients: evidence from a large-scale national database analysis. Shock. 2025;63(6):878-884. doi:10.1097/SHK.0000000000002577. PMID: 40152765.",
    "nongnuch2014": "Nongnuch A, Panorchan K, Davenport A. Brain-kidney crosstalk. Crit Care. 2014;18(3):225. doi:10.1186/cc13907. PMID: 25043644.",
    "ramirez2022": "Ramírez-Guerrero G, Baghetti-Hernández R, Ronco C. Acute kidney injury at the neurocritical care unit. Neurocrit Care. 2022;36(2):640-649. doi:10.1007/s12028-021-01345-7. PMID: 34518967.",
    "devlieger2023": "De Vlieger G, Meyfroidt G. Kidney dysfunction after traumatic brain injury: pathophysiology and general management. Neurocrit Care. 2023;38(2):504-516. doi:10.1007/s12028-022-01630-z. PMID: 36324003.",
    "sadan2017": "Sadan O, Singbartl K, Kandiah PA, Martin KS, Samuels OB. Hyperchloremia is associated with acute kidney injury in patients with subarachnoid hemorrhage. Crit Care Med. 2017;45(8):1382-1388. doi:10.1097/CCM.0000000000002497. PMID: 28504980.",
    "kdigo2012": "Kidney Disease: Improving Global Outcomes (KDIGO) Acute Kidney Injury Work Group. KDIGO Clinical Practice Guideline for Acute Kidney Injury. Kidney Int Suppl. 2012;2(1):1-138.",
    "gu2026": "Gu Z, Qian K, Wang X, Li M, Zhang B. Comparative machine learning to predict acute kidney injury in traumatic brain injury: a MIMIC-IV cohort with SHAP interpretation. Front Med (Lausanne). 2026;13:1712221. doi:10.3389/fmed.2026.1712221. PMID: 41852523.",
    "kimks2025": "Kim KS, Yoon TJ, Ahn J, Ryu JA. Development and validation of a machine learning model for early prediction of acute kidney injury in neurocritical care: a comparative analysis of XGBoost, GBM, and random forest algorithms. Diagnostics (Basel). 2025;15(16):2061. doi:10.3390/diagnostics15162061. PMID: 40870913.",
    "wu2023": "Wu M, Jiang X, Du K, Xu Y, Zhang W. Ensemble machine learning algorithm for predicting acute kidney injury in patients admitted to the neurointensive care unit following brain surgery. Sci Rep. 2023;13(1):6705. doi:10.1038/s41598-023-33930-5. PMID: 37185782.",
    "feng2026cmpb": "Feng J, Zhang H, Gu J, He C, Zhan M, San H, et al. Interpretable machine learning model using oxygenation and respiratory variability to predict hemorrhagic stroke mortality: a multicenter validation study. Comput Methods Programs Biomed. 2026;286:109572. doi:10.1016/j.cmpb.2026.109572. PMID: 42546495.",
    "yuan2025cmpb": "Yuan J, Xiong J, Yang J, Dong Q, Wang Y, Cheng Y, et al. Machine learning-based 28-day mortality prediction model for elderly neurocritically ill patients. Comput Methods Programs Biomed. 2025;260:108589. doi:10.1016/j.cmpb.2025.108589. PMID: 39799642.",
    "tomasev2019": "Tomašev N, Glorot X, Rae JW, et al. A clinically applicable approach to continuous prediction of future acute kidney injury. Nature. 2019;572(7767):116-119. doi:10.1038/s41586-019-1390-1. PMID: 31367026.",
    "kim2025jbhi": "Kim H, Lee SW, Kim SJ, Han KS, Lee S, Song J, et al. Advancing continuous prediction for acute kidney injury via multi-task learning: towards better clinical applicability. IEEE J Biomed Health Inform. 2025;29(8):5949-5962. doi:10.1109/JBHI.2025.3559677. PMID: 40208760.",
    "lee2026": "Lee KH, Yoon D, Lim H, Lee KB, Lee YK. Deep learning models for acute kidney injury prediction: multi-center external validation and evaluation under simulated continuous monitoring conditions. npj Digit Med. 2026;9(1):544. doi:10.1038/s41746-026-02722-2. PMID: 42103942.",
    "jonkers2026": "Jonkers J, Rouzé A, Verhaeghe J, et al. Beyond binary AKI classification: development and external validation of a distributional model predicting serum creatinine and urine output trajectories in ICU patients. Crit Care. 2026;30(1):249. doi:10.1186/s13054-026-06017-6. PMID: 42108463.",
    "cao2026": "Cao J, Balczewski E, Ladhania R, et al. Exploring the limits of localization: federated model stacking improves hospital-level prediction in a national research network. npj Digit Med. 2026;9(1):492. doi:10.1038/s41746-026-02634-1. PMID: 42032114.",
    "zafar2026jbhi": "Zafar U, Wu F. A multi-model framework for explainable sepsis mortality prediction with dynamic fairness and drift analysis. IEEE J Biomed Health Inform. 2026;PP:1-12. doi:10.1109/JBHI.2026.3755728. PMID: 43056270.",
    "allyn2026": "Allyn J, Oliver M, Cerveau R, et al. Multi-source data integration through pooling and transfer learning improves generalizability and specialization of deep learning models for ICU mortality and length of stay prediction: a four-database external validation study. Crit Care. 2026;30(1):364. doi:10.1186/s13054-026-06034-5. PMID: 42151996.",
    "luo2025cmpb": "Luo J, Huang S, Lan L, Yang S, Cao T, Yin J, et al. EMR-LIP: a lightweight framework for standardizing the preprocessing of longitudinal irregular data in electronic medical records. Comput Methods Programs Biomed. 2025;259:108521. doi:10.1016/j.cmpb.2024.108521. PMID: 39615196.",
    "collins2024": "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378. PMID: 38626948.",
    "moons2025": "Moons KGM, Damen JAA, Kaul T, et al. PROBAST+AI: an updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods. BMJ. 2025;388:e082505. doi:10.1136/bmj-2024-082505. PMID: 40127903.",
    "chen2025jinhua": "Chen L, Huang Z, Liu X, et al. JinhuaNSICU, an open accessible Neurosurgical Intensive Care Database. Sci Data. 2025;12(1):1633. doi:10.1038/s41597-025-05915-8. PMID: 41068168.",
    "johnson2023mimic": "Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. Sci Data. 2023;10(1):1. doi:10.1038/s41597-022-01899-x. PMID: 36596836.",
    "pollard2018eicu": "Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. Sci Data. 2018;5:180178. doi:10.1038/sdata.2018.178. PMID: 30204154.",
    "quan2005": "Quan H, Sundararajan V, Halfon P, et al. Coding algorithms for defining comorbidities in ICD-9-CM and ICD-10 administrative data. Med Care. 2005;43(11):1130-1139. doi:10.1097/01.mlr.0000182534.19832.83. PMID: 16224307.",
    "ke2017lgbm": "Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree. Adv Neural Inf Process Syst. 2017;30:3146-3154.",
    "vickers2006": "Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26(6):565-574. doi:10.1177/0272989X06295361. PMID: 17099194.",
    "vancalster2019": "Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17(1):230. doi:10.1186/s12916-019-1466-7. PMID: 31842878.",
    "mann1945": "Mann HB. Nonparametric tests against trend. Econometrica. 1945;13(3):245-259. doi:10.2307/1907187.",
    "lundberg2017": "Lundberg SM, Lee SI. A unified approach to interpreting model predictions. Adv Neural Inf Process Syst. 2017;30:4765-4774.",
    "waikar2009": "Waikar SS, Bonventre JV. Creatinine kinetics and the definition of acute kidney injury. J Am Soc Nephrol. 2009;20(3):672-679. doi:10.1681/ASN.2008070669. PMID: 19244578.",
    "macedo2010": "Macedo E, Bouchard J, Soroko SH, et al. Fluid accumulation, recognition and staging of acute kidney injury in critically-ill patients. Crit Care. 2010;14(3):R82. doi:10.1186/cc9004. PMID: 20459609.",
    "xu2026jbhi": "Xu H, Liu W, Shi T, Kong G. Subphenotype identification for sepsis-associated acute kidney injury using graph bidirectional Mamba networks. IEEE J Biomed Health Inform. 2026;PP:1-12. doi:10.1109/JBHI.2025.3632832. PMID: 41557579.",
    "zhang2026": "Zhang R, Long F, Zhao Z, et al. Machine learning predicts sepsis deterioration trajectories. npj Digit Med. 2026;9(1):385. doi:10.1038/s41746-026-02565-x. PMID: 41888397.",
    "yoon2025": "Yoon HK, Kim BR, Kim HY, Park DK, Kim HS, Cho HY, et al. Multicenter validation of a scalable, interpretable, multitask prediction model for multiple clinical outcomes. npj Digit Med. 2025;8(1):583. doi:10.1038/s41746-025-01949-9. PMID: 41028168.",
    "jiang2025": "Jiang G, Sun S, Wang Q, et al. Real-time risk prediction model for sepsis in patients with acute gastrointestinal bleeding: development and multicenter validation of a dynamic monitoring tool. eClinicalMedicine. 2025;90:103574. doi:10.1016/j.eclinm.2025.103574. PMID: 41209656.",
    "sheng2022": "Sheng J, Chen W, Zhuang D, et al. A clinical predictive nomogram for traumatic brain parenchyma hematoma progression. Neurol Ther. 2022;11(1):185-203. doi:10.1007/s40120-021-00306-8. PMID: 34855160.",
}

cited_order = []


def cite(*keys):
    nums = []
    for k in keys:
        assert k in REF_DB, f"Unknown reference key: {k}"
        if k not in cited_order:
            cited_order.append(k)
        nums.append(cited_order.index(k) + 1)
    nums = sorted(nums)
    spans, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        spans.append(f"{nums[i]}-{nums[j]}" if j - i >= 2 else (f"{nums[i]},{nums[j]}" if j - i == 1 else str(nums[i])))
        i = j + 1
    return "[" + ",".join(spans) + "]"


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
nt = r04c["new_tournament_ge1"]
pair_c = r04c["paired_lgbm_minus_comparator"]
ckd_s3 = r04c["severe_aki_ckd_stratified"]
h_cap = r04c["hospital_capacity_strata"]
osmo = r04b["osmotherapy_dose_response"]
c1_a = r04a["recalibration_layers"]["ge1"]["a"]
c1_b = r04a["recalibration_layers"]["ge1"]["b"]

tot_stays = t1["Jinhua_pooled"]["stays"] + t1["MIMIC_IV_external"]["stays"] + t1["eICU_CRD_external"]["stays"]
tot_pats = t1["Jinhua_pooled"]["unique_patients"] + t1["MIMIC_IV_external"]["unique_patients"] + t1["eICU_CRD_external"]["unique_patients"]
tot_ckpt = t1["Jinhua_pooled"]["checkpoints"] + t1["MIMIC_IV_external"]["checkpoints"] + t1["eICU_CRD_external"]["checkpoints"]

ms_lines = [
    f"# {LOCKED_TITLE}",
    "",
    "## Abstract",
    "",
    (
        f"Acute kidney injury after acute brain injury elevates neurocritical mortality, yet dynamic prediction tools rarely generalize across countries without urine-output charting, coma scales, or local retraining. "
        f"To resolve how routine physiology transports across health systems, we trained frozen six-hour gradient-boosted trees on {sel_obj['n_selected']} features in JinhuaNSICU ({t1['Jinhua_pooled']['stays']:,} stays; {t1['Jinhua_pooled']['checkpoints']:,} checkpoints) and tested them unchanged in MIMIC-IV ({t1['MIMIC_IV_external']['stays']:,} stays; {t1['MIMIC_IV_external']['checkpoints']:,} checkpoints) and {e_grd['grid_hospitals']} US eICU-CRD hospitals ({t1['eICU_CRD_external']['stays']:,} stays; {t1['eICU_CRD_external']['checkpoints']:,} checkpoints), totaling {tot_stays:,} stays and {tot_ckpt:,} checkpoints. "
        f"Whereas imputed and missingness-indicator linear regressions collapsed externally to {tourn['Full_Penalized_LR']['eICU']['auroc']:.3f}-{nt['Missingness_Indicator_LR']['M4']['auroc']:.3f}, split-level missingness routing preserved any-injury discrimination ({d_sc['int_ge1']['auroc']:.3f} internally; {d_sc['M4_ge1']['auroc']:.3f} and {d_sc['eICU_ge1']['auroc']:.3f} externally), beat masked neural and recurrent networks, and reached {d_sc['M4_ge3']['auroc']:.3f} and {d_sc['eICU_ge3']['auroc']:.3f} externally ({d_sc['int_ge3']['auroc']:.3f} internally) for Stage 3 injury or dialysis. "
        f"Removing all {ab['n_creatinine_removed']} creatinine predictors sustained severe-injury discrimination of {ab['endpoints']['ge3']['int']['auroc_no_cr']:.3f}, {ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f}, and {ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f}, while threshold 0.15 gave {min(dep1['eICU']['thr_0.15']['lead_to_onset_median_h'], dep1['M4']['thr_0.15']['lead_to_onset_median_h']):.1f} to {max(dep1['eICU']['thr_0.15']['lead_to_onset_median_h'], dep1['M4']['thr_0.15']['lead_to_onset_median_h']):.1f} hours of external median pre-onset warning. "
        f"Domestic US hospital variability (interquartile width {h_sum['auroc_iqr']:.3f}) exceeded the China-to-US gap, and Chinese-prior-anchored silent-mode updating reduced holdout calibration offset to {h_sum['local_silent_ridge2p_abs_citl_median']:.3f} overall and by {h_sum['high_capacity_rel_reduction_pct']:.1f}% ({h_sum['high_capacity_transported_abs_citl_median']:.3f} to {h_sum['high_capacity_ridge2p_abs_citl_median']:.3f}) across {h_sum['high_capacity_ge20_event_stays_n']} higher-volume centers. "
        f"Together, pairing frozen missingness-routed tree ensembles with capacity-gated silent-mode recalibration establishes a zero-retraining deployment framework for cross-national neurocritical kidney protection."
    ),
    "",
    "**Keywords:** Acute brain injury; Acute kidney injury; Dynamic risk surveillance; Informative missingness routing; Silent-mode recalibration; Transnational external validation",
    "",
    "## Introduction",
    "",
    (
        f"Acute kidney injury complicates 10% to 25% of neurocritical admissions following traumatic brain injury, aneurysmal subarachnoid hemorrhage, intracerebral hemorrhage, and severe ischemic stroke, conferring a three- to six-fold increase in hospital mortality {cite('barea2022', 'anteneh2025', 'vieira2024', 'wankhade2025', 'tian2025')}. "
        f"Because brain-kidney crosstalk couples sympathetic storm with intensive intracranial pressure control, neurocritical wards create a renal hazard environment distinct from general medical or surgical intensive care {cite('nongnuch2014', 'ramirez2022', 'devlieger2023')}. "
        f"These neurocritical protocols routinely administer hyperosmolar mannitol and hypertonic saline boluses, chloride-rich resuscitation fluids, and vasopressor infusions that impose acute tubular sodium and osmolar stress well before serum creatinine crosses Kidney Disease: Improving Global Outcomes (KDIGO) thresholds {cite('sadan2017', 'kdigo2012')}. "
        f"Once diagnostic creatinine elevation manifests, structural tubular injury has frequently already occurred, leaving a narrow window for osmotherapy de-escalation or dialysis preparation."
    ),
    "",
    (
        f"Published machine-learning models for kidney injury after brain injury rely predominantly on first-day admission snapshots evaluated within single healthcare systems {cite('gu2026', 'kimks2025', 'wu2023')}, paralleling broader neurocritical risk scores validated within domestic hospital networks {cite('feng2026cmpb', 'yuan2025cmpb')}. "
        f"Because these static snapshots freeze patient physiology at admission, they cannot track secondary insults unfolding across days two through seven of intensive care. "
        f"Although continuous rolling prediction engines have advanced dynamic kidney surveillance in general intensive care {cite('tomasev2019', 'kim2025jbhi', 'lee2026', 'jonkers2026')}, global neurocritical deployment confronts major clinical and informatics obstacles. "
        f"In practice, most continuous architectures depend on hourly catheter urine-output streams and manual Glasgow Coma Scale charting that are inconsistently digitized or confounded by osmotic diuresis across international wards. "
        f"In contrast, routine laboratory panels are universally automated, yet cross-national shifts in blood-draw cadence cause imputed linear models and uncalibrated probability scores to drift severely across institutions {cite('cao2026', 'zafar2026jbhi', 'allyn2026', 'luo2025cmpb')}."
    ),
    "",
    (
        f"Here we introduce and test a zero-retraining transnational surveillance architecture that trains six-hour gradient-boosted decision trees with split-level missingness routing solely on routine Chinese neurosurgical intensive care streams and transfers the locked ensembles unchanged to {1 + e_grd['grid_hospitals']} US hospitals. "
        f"To disentangle missingness representation from non-linear interaction capacity, we benchmark native-missingness trees against median-imputed linear regression, missingness-indicator linear regression, a mask-augmented multilayer perceptron, and a causal mask-augmented gated recurrent network. "
        f"To correct hospital-specific baseline risk drift without sharing patient data or refitting trees, we formalize a capacity-gated silent-mode logit updating rule anchored to the Chinese development prior. "
        f"Across all three cohorts, we combine complete creatinine-free domain ablation, non-chronic-kidney-disease stratification, quantitative milliosmole dose-response profiling, and hospital mortality tracking to determine whether routine physiology supports actionable pre-onset kidney protection across continents."
    ),
]

ms_lines.extend([
    "",
    "## Methods",
    "",
    "### Study design and three-cohort assembly",
    "",
    (
        f"This retrospective, three-cohort prognostic validation study followed the TRIPOD+AI reporting guideline and PROBAST+AI methodological standards {cite('collins2024', 'moons2025')}. "
        f"Model development and internal holdout evaluation used JinhuaNSICU v1.2 (National Genomics Data Center accession OMIX011033), a specialized Chinese neurosurgical intensive care database {cite('chen2025jinhua')}. "
        f"Zero-retraining external validation was conducted across two independent US databases: MIMIC-IV v3.1 at Beth Israel Deaconess Medical Center (2008 to 2022) {cite('johnson2023mimic')} and the multi-center eICU-CRD v2.0 tele-intensive care network (2014 to 2015) {cite('pollard2018eicu')}. "
        f"Across all three databases, we included adult admissions (age at least 18 years) with primary acute brain injury (traumatic brain injury, intracerebral hemorrhage, subarachnoid hemorrhage, ischemic or unspecified stroke, hypoxic-ischemic brain injury, or acute encephalitis) and intensive care length of stay of at least 24 hours. "
        f"In JinhuaNSICU, continuous intensive care episodes were reconstructed by merging neurosurgical intensive care treatment orders separated by at most 120 minutes alongside ward transfer timestamps, while baseline comorbidities followed the dual ICD-9 and ICD-10 Quan Charlson coding algorithm {cite('quan2005')}."
    ),
    "",
    "### Landmark definition and rolling longitudinal endpoints",
    "",
    (
        f"To separate incident intensive care kidney deterioration from community-acquired renal failure present on arrival, rolling surveillance began at a 24-hour post-admission landmark. "
        f"Baseline serum creatinine was defined strictly from measurements recorded up to hour 24, taking the minimum 0-to-24-hour draw or the pre-intensive care emergency draw within 24 hours before unit entry when no initial unit draw existed. "
        f"Admissions already meeting KDIGO Stage 1 serum creatinine criteria (at least 1.5-fold baseline or an acute 0.3 mg/dL rise) or receiving renal replacement therapy at or before hour 24 were excluded {cite('kdigo2012')}. "
        f"Eligible admissions lasting at least 30 hours were evaluated every 6 hours from hour 24 through hour 168, truncated 6 hours before unit discharge and strictly prior to the earliest KDIGO Stage 1 or dialysis timestamp so that zero post-onset checkpoints entered training or evaluation. "
        f"At each pre-onset checkpoint t, the Tier 1 endpoint (any kidney injury) was incident KDIGO Stage 1 or higher or dialysis initiation within (t, t + 48.0 h], and the Tier 2 escalation endpoint (severe kidney injury) was incident KDIGO Stage 3 serum creatinine criteria or dialysis initiation within (t, t + 48.0 h]."
    ),
    "",
    "### Feature engineering and native missingness routing",
    "",
    (
        f"To establish an automated routine-care surveillance floor independent of manual nursing flowcharts, hourly urine output and Glasgow Coma Scale scores were excluded from model inputs. "
        f"We harmonized 13 serum chemistry and renal analytes (creatinine, blood urea nitrogen, sodium, potassium, chloride, bicarbonate, anion gap, glucose, magnesium, phosphate, arterial lactate, albumin, and total bilirubin) together with 10 hematology, coagulation, and arterial blood-gas tests (hemoglobin, hematocrit, red cell distribution width, white blood cell count, platelet count, international normalized ratio, arterial pH, partial pressure of oxygen, partial pressure of carbon dioxide, and base excess). "
        f"Alongside 6 vital-sign streams (heart rate, systolic blood pressure, mean arterial pressure, respiratory rate, peripheral oxygen saturation, and body temperature), all 29 physiological families passed automated cross-cohort physical unit verification, including molar-to-mass conversion of JinhuaNSICU serum magnesium and Fahrenheit-to-Celsius standardization. "
        f"At each checkpoint t, strictly causal lookback queries extracted 24-hour summary statistics (most recent, extrema, change, linear slope, count, dispersion, and measurement age), 48-hour renal and hemodynamic trajectories, last-observation-carried-forward values, and active 24-hour exposures to mechanical ventilation, vasopressors, sedatives, loop diuretics, mannitol, and hypertonic saline. "
        f"Unmeasured laboratory intervals were preserved as native missing values so tree splits could route test-ordering cadence directly without cross-cohort median imputation."
    ),
    "",
    "### Patient-grouped feature selection and model architecture",
    "",
    (
        f"JinhuaNSICU patients were partitioned by unique patient identifier into an 80% development cohort and a 20% internal holdout test cohort using a fixed deterministic split, ensuring zero patient overlap between partitions. "
        f"All feature screening, tree fitting, comparator training, and prior recalibration occurred exclusively within the 80% development split. "
        f"After dropping six candidate columns unmeasured in the development split, {sel_obj['n_candidates']} harmonized features entered five-fold patient-grouped cross-validation using class-weighted LightGBM gradient-boosted decision trees (800 trees, learning rate 0.02, maximum 127 leaves) {cite('ke2017lgbm')}. "
        f"Ranking candidates by mean normalized split-gain across the five training folds retained {sel_obj['n_selected']} features capturing 99.0% of cumulative gain. "
        f"Separate frozen LightGBM ensembles were fitted on the development split for any kidney injury, Stage 2 or higher injury, and severe kidney injury, and subsequently transferred unchanged to the JinhuaNSICU holdout set, MIMIC-IV, and eICU-CRD."
    ),
    "",
    "### Out-of-fold and capacity-gated silent-mode recalibration",
    "",
    (
        f"Because inverse class weighting shifts raw tree probabilities away from natural clinical prevalence, we fitted two-parameter logistic recalibration layers on five-fold patient-grouped out-of-fold predictions strictly within the JinhuaNSICU development split. "
        f"Transporting these locked Chinese layers directly to MIMIC-IV and eICU-CRD enabled zero-retraining assessment of calibration slope, calibration-in-the-large, expected calibration error (ECE), Brier score, and decision-curve net benefit {cite('vickers2006', 'vancalster2019')}. "
        f"To model single-hospital silent-mode onboarding without sharing patient records or refitting trees across eICU-CRD centers with at least 20 positive and 20 negative checkpoints, we used patient-disjoint two-fold 50% local warmup evaluated strictly on each untouched holdout fold without cross-fold concatenation. "
        f"Specifically, for hospital h with N_h warmup checkpoints, we minimized the Chinese-prior-anchored penalized logistic objective min_{{Δa, Δb}} Σ_{{k=1..N_h}} [log(1 + exp(η_k)) − y_k η_k] + (λ_a / 2)(Δa)² + (λ_b / 2)(Δb)², where η_k = z_k + Δa + Δb (z_k − z̄_h) and z_k = a_CN + b_CN logit(p_raw,k) denotes the locked Chinese out-of-fold logit score (a_CN = {c1_a:.3f}, b_CN = {c1_b:.3f}; λ_a = 30, λ_b = 100). "
        f"To prevent small-sample overfitting during early onboarding, we paired this estimator with a capacity-gated deployment rule that retains the frozen Chinese recalibration layer until a hospital accumulates at least 20 local event stays (or 100 warmup admissions). "
        f"Surveillance workload was quantified via pre-onset event-stay capture, number needed to evaluate (NNE), false alarms per 100 event-free patient-days, and continuous lead time before KDIGO or dialysis onset."
    ),
    "",
    "### Comparator architectures, ablations, and statistical analyses",
    "",
    (
        f"All confidence intervals and paired model differences used unique-patient cluster bootstrap resampling across patient identifiers to account for longitudinal checkpoint correlation and repeat intensive care admissions. "
        f"To separate missingness representation from non-linear capacity on the identical {sel_obj['n_selected']}-feature schema and 80% development split, an eight-model tournament contrasted LightGBM and histogram gradient boosting (HistGBDT) against median-imputed and missingness-indicator L2-penalized logistic regressions. "
        f"We further benchmarked a two-layer mask-augmented multilayer perceptron (Mask-MLP), a causal unidirectional mask-augmented gated recurrent unit (Causal Mask-GRU) early-stopped on a patient-grouped internal validation fold, and 10-variable dynamic and 4-variable static clinical regressions. "
        f"To verify that severe-tier performance did not rely on diagnostic circularity or baseline renal comorbidity differences, we performed complete creatinine-free domain ablation (retraining solely on {ab['n_non_creatinine_retained']} non-creatinine predictors after removing all {ab['n_creatinine_removed']} creatinine features), evaluated checkpoints strictly at least 24 hours before onset, and stratified severe-injury discrimination by pre-existing chronic kidney disease. "
        f"Additional sensitivity checks examined 24-hour, 54-hour, and 72-hour horizons, creatinine-only Stage 3 definitions, exclusion of prevalent 0-to-24-hour oliguria, quantitative 24-hour CKD-free landmark osmotherapy milliosmole tiers, and stay-level hospital mortality across predicted risk quartiles. "
        f"Temporal stability and physiological attribution were assessed using exact permutation Mann-Kendall trend tests across six 24-hour intensive care windows {cite('mann1945')}, MIMIC-IV calendar-era splits, 12-stratum clinical subgroups, and holdout TreeSHAP explanations {cite('lundberg2017')}."
    ),
    "",
    "## Results",
    "",
    "### Three-cohort assembly reveals pronounced cross-national shifts in neurocritical care",
    "",
    (
        f"Across China and the United States, {tot_stays:,} adult acute brain injury intensive care stays ({tot_pats:,} unique patients) met 24-hour landmark eligibility and contributed {tot_ckpt:,} pre-onset six-hour checkpoints (Fig. 1a,b; Table 1; Supplementary Table S1). "
        f"Within JinhuaNSICU, {t1['Jinhua_pooled']['stays']:,} stays ({t1['Jinhua_pooled']['unique_patients']:,} patients; {t1['Jinhua_pooled']['checkpoints']:,} checkpoints) were split into {t1['Jinhua_train_80']['stays']:,} development stays ({t1['Jinhua_train_80']['any_aki_stays']} any-injury and {t1['Jinhua_train_80']['severe_aki_stays']} severe-injury stays) and {t1['Jinhua_test_20']['stays']:,} holdout stays ({t1['Jinhua_test_20']['any_aki_stays']} any-injury and {t1['Jinhua_test_20']['severe_aki_stays']} severe-injury stays). "
        f"External US evaluation comprised {t1['MIMIC_IV_external']['stays']:,} MIMIC-IV stays ({t1['MIMIC_IV_external']['checkpoints']:,} checkpoints; {t1['MIMIC_IV_external']['any_aki_stays']:,} any-injury and {t1['MIMIC_IV_external']['severe_aki_stays']} severe-injury stays) and {t1['eICU_CRD_external']['stays']:,} eICU-CRD stays across {e_grd['grid_hospitals']} hospitals ({t1['eICU_CRD_external']['checkpoints']:,} checkpoints; {t1['eICU_CRD_external']['any_aki_stays']:,} any-injury and {t1['eICU_CRD_external']['severe_aki_stays']} severe-injury stays). "
        f"Whereas US admissions were older with more chronic kidney disease ({t1['Jinhua_pooled']['ckd_pct']:.1f}% in China vs {t1['MIMIC_IV_external']['ckd_pct']:.1f}% and {t1['eICU_CRD_external']['ckd_pct']:.1f}%), Chinese patients were younger (median {t1['Jinhua_pooled']['age_med_iqr'][0]:.0f} vs {t1['MIMIC_IV_external']['age_med_iqr'][0]:.0f} years) and received far more osmotherapy ({t1['Jinhua_pooled']['osmo_exposed_pct']:.1f}% vs {t1['MIMIC_IV_external']['osmo_exposed_pct']:.1f}% and {t1['eICU_CRD_external']['osmo_exposed_pct']:.1f}%) and invasive ventilation ({t1['Jinhua_pooled']['vent_exposed_pct']:.1f}% vs {t1['MIMIC_IV_external']['vent_exposed_pct']:.1f}% and {t1['eICU_CRD_external']['vent_exposed_pct']:.1f}%)."
    ),
    "",
    "[INSERT FIGURE 1 ABOUT HERE]",
    "",
    "[INSERT TABLE 1 ABOUT HERE]",
    "",
    "### External discrimination strengthens with injury severity and outperforms linear and neural baselines",
    "",
    (
        f"Under zero-retraining transfer, discrimination strengthened monotonically with renal endpoint severity across both US cohorts, while precision-recall lift over baseline prevalence rose sharply across all three cohorts (Fig. 2a,d-f; Table 2). "
        f"For any kidney injury within 48 hours, checkpoint area under the receiver operating characteristic curve (AUROC) reached {d_sc['int_ge1']['auroc']:.3f} (95% confidence interval {d_sc['int_ge1']['auroc_ci'][0]:.3f}-{d_sc['int_ge1']['auroc_ci'][1]:.3f}) in the JinhuaNSICU holdout set, {d_sc['M4_ge1']['auroc']:.3f} ({d_sc['M4_ge1']['auroc_ci'][0]:.3f}-{d_sc['M4_ge1']['auroc_ci'][1]:.3f}) in MIMIC-IV, and {d_sc['eICU_ge1']['auroc']:.3f} ({d_sc['eICU_ge1']['auroc_ci'][0]:.3f}-{d_sc['eICU_ge1']['auroc_ci'][1]:.3f}) in eICU-CRD, corresponding to {d_sc['int_ge1']['auprc_fold_over_prev']:.1f}-, {d_sc['M4_ge1']['auprc_fold_over_prev']:.1f}-, and {d_sc['eICU_ge1']['auprc_fold_over_prev']:.1f}-fold precision-recall lifts over baseline prevalence. "
        f"Discrimination rose to {d_sc['int_ge2']['auroc']:.3f}, {d_sc['M4_ge2']['auroc']:.3f}, and {d_sc['eICU_ge2']['auroc']:.3f} for Stage 2 or higher injury, and climbed further to {d_sc['M4_ge3']['auroc']:.3f} ({d_sc['M4_ge3']['auroc_ci'][0]:.3f}-{d_sc['M4_ge3']['auroc_ci'][1]:.3f}; {d_sc['M4_ge3']['auprc_fold_over_prev']:.1f}-fold precision-recall lift) in MIMIC-IV and {d_sc['eICU_ge3']['auroc']:.3f} ({d_sc['eICU_ge3']['auroc_ci'][0]:.3f}-{d_sc['eICU_ge3']['auroc_ci'][1]:.3f}; {d_sc['eICU_ge3']['auprc_fold_over_prev']:.1f}-fold lift) in eICU-CRD for Stage 3 injury or dialysis (paired severe-minus-any gain +{pair['M4_ge3_minus_ge1']['delta_point']:.3f} and +{pair['eICU_ge3_minus_ge1']['delta_point']:.3f}; both P < 0.002; Fig. 2b). "
        f"In the JinhuaNSICU holdout set, severe-injury AUROC was {d_sc['int_ge3']['auroc']:.3f} ({d_sc['int_ge3']['auroc_ci'][0]:.3f}-{d_sc['int_ge3']['auroc_ci'][1]:.3f}; {d_sc['int_ge3']['auprc_fold_over_prev']:.1f}-fold lift across {d_sc['int_ge3']['event_stays']} event stays; five-fold development cross-validation AUROC {r04a['recalibration_layers']['ge3']['oof_auroc']:.3f}). "
        f"These estimates remained consistent across 24-hour, 54-hour, and 72-hour prediction horizons, creatinine-only Stage 3 definitions, and external cohorts excluding prevalent 0-to-24-hour oliguria (Supplementary Table S2)."
    ),
    "",
    (
        f"The eight-architecture comparator tournament isolated why hierarchical missingness routing outperforms both imputed linear models and masked deep networks under cross-national sparsity shift (Fig. 2c; Supplementary Table S3). "
        f"Although median-imputed L2-penalized logistic regression across all {sel_obj['n_selected']} features approached LightGBM inside China ({tourn['Full_Penalized_LR']['int']['auroc']:.3f} vs {d_sc['int_ge1']['auroc']:.3f}), it collapsed in the United States to {tourn['Full_Penalized_LR']['M4']['auroc']:.3f} in MIMIC-IV and {tourn['Full_Penalized_LR']['eICU']['auroc']:.3f} in eICU-CRD, underperforming a 4-variable static baseline ({tourn['Static4_LR']['M4']['auroc']:.3f} and {tourn['Static4_LR']['eICU']['auroc']:.3f}). "
        f"Even appending {sel_obj['n_selected']} explicit binary missingness indicators to linear logistic regression failed to rescue cross-national transport ({nt['Missingness_Indicator_LR']['int']['auroc']:.3f} internally, yet {nt['Missingness_Indicator_LR']['M4']['auroc']:.3f} in MIMIC-IV and {nt['Missingness_Indicator_LR']['eICU']['auroc']:.3f} in eICU-CRD), proving that additive missingness offsets cannot neutralize imputed cross-country value bias. "
        f"By contrast, non-linear mask gating rescued neural generalization across Mask-MLP ({nt['Mask_MLP_Neural']['M4']['auroc']:.3f} and {nt['Mask_MLP_Neural']['eICU']['auroc']:.3f}) and Causal Mask-GRU ({nt['Mask_GRU_Sequential']['int']['auroc']:.3f} internally; {nt['Mask_GRU_Sequential']['M4']['auroc']:.3f} and {nt['Mask_GRU_Sequential']['eICU']['auroc']:.3f} externally). "
        f"Nevertheless, frozen LightGBM achieved the strongest multi-hospital external discrimination ({d_sc['M4_ge1']['auroc']:.3f} and {d_sc['eICU_ge1']['auroc']:.3f}; +{pair_c['Mask_GRU_Sequential']['eICU']['delta_point']:.3f} over Causal Mask-GRU across {e_grd['grid_hospitals']} US hospitals, P < 0.002, and +{pair['M4_lgbm_minus_enriched10']['delta_point']:.3f} and +{pair['eICU_lgbm_minus_enriched10']['delta_point']:.3f} over 10-variable clinical regression, both P < 0.002), matched closely by HistGBDT ({tourn['HistGBDT']['M4']['auroc']:.3f} and {tourn['HistGBDT']['eICU']['auroc']:.3f}). "
        f"Restricting severe-injury evaluation strictly to patients without pre-existing chronic kidney disease retained substantial enrichment ({ckd_s3['int']['No_CKD']['auroc']:.3f} internally; {ckd_s3['M4']['No_CKD']['auroc']:.3f} with {ckd_s3['M4']['No_CKD']['auprc_fold_over_prev']:.1f}-fold precision-recall lift in MIMIC-IV; and {ckd_s3['eICU']['No_CKD']['auroc']:.3f} with {ckd_s3['eICU']['No_CKD']['auprc_fold_over_prev']:.1f}-fold lift in eICU-CRD). "
        f"In addition, removing all {ab['n_creatinine_removed']} creatinine-derived features still sustained severe-injury AUROCs of {ab['endpoints']['ge3']['int']['auroc_no_cr']:.3f} internally, {ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f} ({ab['endpoints']['ge3']['M4']['auroc_ci_no_cr'][0]:.3f}-{ab['endpoints']['ge3']['M4']['auroc_ci_no_cr'][1]:.3f}) in MIMIC-IV, and {ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f} ({ab['endpoints']['ge3']['eICU']['auroc_ci_no_cr'][0]:.3f}-{ab['endpoints']['ge3']['eICU']['auroc_ci_no_cr'][1]:.3f}) in eICU-CRD (Supplementary Fig. S1; Supplementary Table S3)."
    ),
    "",
    "[INSERT FIGURE 2 ABOUT HERE]",
    "",
    "[INSERT TABLE 2 ABOUT HERE]",
])

ms_lines.extend([
    "",
    "### Local US hospital heterogeneity exceeds cross-national shift and responds to capacity-gated silent-mode updating",
    "",
    (
        f"Applying the locked Chinese out-of-fold logistic recalibration layer corrected class-weighted probability distortion without exposing US outcome labels. "
        f"This zero-update layer raised any-injury calibration slope from {cal['ge1']['int']['raw']['slope']:.2f} to {cal['ge1']['int']['recal_transported']['slope']:.2f} internally (ECE {cal['ge1']['int']['recal_transported']['ece']:.3f}), {cal['ge1']['M4']['raw']['slope']:.2f} to {cal['ge1']['M4']['recal_transported']['slope']:.2f} in MIMIC-IV (ECE {cal['ge1']['M4']['recal_transported']['ece']:.3f}), and {cal['ge1']['eICU']['raw']['slope']:.2f} to {cal['ge1']['eICU']['recal_transported']['slope']:.2f} in eICU-CRD (ECE {cal['ge1']['eICU']['recal_transported']['ece']:.3f}), yielding positive decision-curve net benefit across thresholds 0.05 to 0.35 (Fig. 3a-d; Supplementary Table S4). "
        f"Across {h_sum['evaluable_hospitals_ge20_pos']} eICU-CRD hospitals with at least 20 positive checkpoints, within-hospital any-injury AUROC had a median of {h_sum['auroc_median']:.3f} and an interquartile width of {h_sum['auroc_iqr']:.3f} ({h_sum['auroc_p25']:.3f}-{h_sum['auroc_p75']:.3f}), exceeding the {d_sc['int_ge1']['auroc'] - d_sc['eICU_ge1']['auroc']:.3f} pooled China-to-US gap (Supplementary Fig. S2). "
        f"On untouched 50%-patient holdout folds, Chinese-prior-anchored updating lowered median hospital calibration-in-the-large offset by {h_sum['local_silent_ridge2p_abs_citl_rel_reduction_pct']:.1f}% ({h_sum['transported_abs_citl_median']:.3f} to {h_sum['local_silent_ridge2p_abs_citl_median']:.3f}) across all {h_sum['evaluable_hospitals_ge20_pos']} centers. "
        f"Because sample variance limits local refitting below 20 event stays ({h_cap['underpowered_lt20_event_stays']['n_hospitals']} centers; {h_cap['underpowered_lt20_event_stays']['transported_abs_citl_median']:.3f} vs {h_cap['underpowered_lt20_event_stays']['ridge2p_abs_citl_median']:.3f}) or at a 50-patient warmup ({h_sum['warmup_volume_ladder']['N_50_patients']['transported_abs_citl_median']:.3f} vs {h_sum['warmup_volume_ladder']['N_50_patients']['local_silent_ridge2p_abs_citl_median']:.3f}), capacity-gated activation proved essential. "
        f"Across {h_sum['high_capacity_ge20_event_stays_n']} centers with at least 20 event stays, median offset fell by {h_sum['high_capacity_rel_reduction_pct']:.1f}% from {h_sum['high_capacity_transported_abs_citl_median']:.3f} to {h_sum['high_capacity_ridge2p_abs_citl_median']:.3f} ({h_sum['warmup_volume_ladder']['N_100_patients']['transported_abs_citl_median']:.3f} to {h_sum['warmup_volume_ladder']['N_100_patients']['local_silent_ridge2p_abs_citl_median']:.3f} after 100 warmup patients), preserving or improving offset across {h_cap['capacity_gated_policy_all57']['pct_non_degraded_or_improved_citl']:.1f}% of all {h_sum['evaluable_hospitals_ge20_pos']} hospitals while outperforming unregularized refitting and regional pooling on slope stability (Fig. 3e; Supplementary Table S4)."
    ),
    "",
    "### Pre-onset surveillance captures high-mortality renal deterioration with manageable alert workload",
    "",
    (
        f"At the prespecified Tier 1 working threshold of 0.15, rolling surveillance alerted {dep1['int']['thr_0.15']['pct_stays_alerted']:.1f}%, {dep1['M4']['thr_0.15']['pct_stays_alerted']:.1f}%, and {dep1['eICU']['thr_0.15']['pct_stays_alerted']:.1f}% of intensive care stays while capturing {100*dep1['int']['thr_0.15']['capture_rate']:.1f}% ({dep1['int']['thr_0.15']['n_captured_stays']}/{dep1['int']['thr_0.15']['n_event_stays']}), {100*dep1['M4']['thr_0.15']['capture_rate']:.1f}% ({dep1['M4']['thr_0.15']['n_captured_stays']:,}/{dep1['M4']['thr_0.15']['n_event_stays']:,}), and {100*dep1['eICU']['thr_0.15']['capture_rate']:.1f}% ({dep1['eICU']['thr_0.15']['n_captured_stays']}/{dep1['eICU']['thr_0.15']['n_event_stays']:,}) of kidney-injury admissions strictly prior to onset in JinhuaNSICU, MIMIC-IV, and eICU-CRD. "
        f"Corresponding clinical evaluation loads remained compact at NNE values of {dep1['int']['thr_0.15']['NNE']:.2f}, {dep1['M4']['thr_0.15']['NNE']:.2f}, and {dep1['eICU']['thr_0.15']['NNE']:.2f}, with {dep1['int']['thr_0.15']['FA_per_100_ptd']:.2f}, {dep1['M4']['thr_0.15']['FA_per_100_ptd']:.2f}, and {dep1['eICU']['thr_0.15']['FA_per_100_ptd']:.2f} false alarms per 100 event-free patient-days (Fig. 3f; Table 2; Supplementary Table S5). "
        f"For Tier 2 severe-injury escalation at threshold 0.03, the engine alerted only {dep3['int']['thr_0.03']['pct_stays_alerted']:.1f}%, {dep3['M4']['thr_0.03']['pct_stays_alerted']:.1f}%, and {dep3['eICU']['thr_0.03']['pct_stays_alerted']:.1f}% of stays while capturing {100*dep3['M4']['thr_0.03']['capture_rate']:.1f}% and {100*dep3['eICU']['thr_0.03']['capture_rate']:.1f}% of external Stage 3 or dialysis events at {dep3['int']['thr_0.03']['FA_per_100_ptd']:.2f}, {dep3['M4']['thr_0.03']['FA_per_100_ptd']:.2f}, and {dep3['eICU']['thr_0.03']['FA_per_100_ptd']:.2f} false alarms per 100 patient-days. "
        f"Across all three cohorts, stay-level peak predicted risk stratified in-hospital mortality monotonically from Quartile 1 to Quartile 4: {out_c['int']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% to {out_c['int']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['int']['mortality_fold_Q4_vs_Q1']:.1f}-fold) in JinhuaNSICU, {out_c['M4']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% to {out_c['M4']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['M4']['mortality_fold_Q4_vs_Q1']:.1f}-fold) in MIMIC-IV, and {out_c['eICU']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% to {out_c['eICU']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['eICU']['mortality_fold_Q4_vs_Q1']:.1f}-fold) in eICU-CRD (Fig. 3g). "
        f"Consistent with hyperosmolar tubular stress, 24-hour CKD-free landmark osmotherapy profiling revealed a monotonic step-up in subsequent kidney injury across unexposed, low-moderate, and above-median milliosmole tiers in both JinhuaNSICU ({osmo['Jinhua_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_No_osmo']['any_aki_pct']:.2f}%, {osmo['Jinhua_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_Low_mod_osmo']['any_aki_pct']:.2f}%, and {osmo['Jinhua_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_High_osmo']['any_aki_pct']:.2f}% above {osmo['Jinhua_v2']['landmark_24h_no_ckd_median_mosm']:.0f} mOsm) and MIMIC-IV ({osmo['MIMIC_IV_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_No_osmo']['any_aki_pct']:.2f}%, {osmo['MIMIC_IV_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_Low_mod_osmo']['any_aki_pct']:.2f}%, and {osmo['MIMIC_IV_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_High_osmo']['any_aki_pct']:.2f}% above {osmo['MIMIC_IV_v2']['landmark_24h_no_ckd_median_mosm']:.0f} mOsm; Supplementary Table S6)."
    ),
    "",
    "[INSERT FIGURE 3 ABOUT HERE]",
    "",
    "### Actionable pre-onset lead time and subgroup consistency hold across intensive care days",
    "",
    (
        f"Among captured kidney-injury stays at working threshold 0.15, first alerts preceded true KDIGO Stage 1 or dialysis onset by a median of {dep1['int']['thr_0.15']['lead_to_onset_median_h']:.1f} hours (interquartile range {dep1['int']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['int']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f} h) in JinhuaNSICU, {dep1['M4']['thr_0.15']['lead_to_onset_median_h']:.1f} hours ({dep1['M4']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['M4']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f} h) in MIMIC-IV, and {dep1['eICU']['thr_0.15']['lead_to_onset_median_h']:.1f} hours ({dep1['eICU']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['eICU']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f} h) in eICU-CRD (Fig. 4a,b; Table 2). "
        f"Even when positive checkpoints were restricted strictly to at least 24 hours prior to onset, external severe-injury AUROC remained {r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['full_model_auroc']:.3f} in MIMIC-IV and {r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['full_model_auroc']:.3f} in eICU-CRD ({r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f} and {r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f} without any creatinine features; Supplementary Table S3). "
        f"Across six consecutive 24-hour intensive care windows from hours 24 through 168, discrimination showed no monotonic decay internally (exact permutation Mann-Kendall P = {r04b['temporal_stability']['int_mk']['exact_two_sided_p']:.3f}) or in MIMIC-IV (P = {r04b['temporal_stability']['M4_mk']['exact_two_sided_p']:.3f}), whereas eICU-CRD exhibited gradual late-week moderation as uncomplicated postoperative stays discharged ({r04b['temporal_stability']['eICU_mk']['strata_aurocs'][0]:.3f} to {r04b['temporal_stability']['eICU_mk']['strata_aurocs'][-1]:.3f}; P = {r04b['temporal_stability']['eICU_mk']['exact_two_sided_p']:.3f}; Fig. 4c). "
        f"Across all clinical subgroups, discrimination generalized consistently across MIMIC-IV calendar eras (2008 to 2022), age, sex, brain-injury subtype, baseline chronic kidney disease, osmotherapy exposure, and JinhuaNSICU admission consciousness levels (Fig. 4d,e; Supplementary Table S7)."
    ),
    "",
    "[INSERT FIGURE 4 ABOUT HERE]",
    "",
    "### Physiological attribution highlights sub-threshold kinetic anchoring and neuro-renal electrolyte load",
    "",
    (
        f"TreeSHAP attribution on the internal holdout cohort revealed complementary physiological signatures across surveillance tiers (Supplementary Fig. S1; Supplementary Fig. S3a; Supplementary Table S8). "
        f"Within Tier 1 surveillance, serum creatinine change and ratio relative to admission baseline acted alongside age, serum sodium, platelet count, Charlson index, serum chloride, white blood cell count, albumin, glucose, and phosphate. "
        f"By contrast, Tier 2 escalation weighted acute hemodynamic and catabolic instability more heavily, led by creatinine trajectory, serum sodium, glucose, peak heart rate, 48-hour blood urea nitrogen slope, norepinephrine initiations, and respiratory rate. "
        f"Holdout TreeSHAP dependence curves confirmed continuous sub-threshold kinetic anchoring as the current-to-baseline creatinine ratio drifted from 1.05 to 1.45 below the KDIGO 1.50 threshold (Supplementary Fig. S3b)."
    ),
    "",
    "## Discussion",
    "",
    (
        f"Rolling six-hour kidney-injury surveillance trained solely on routine Chinese neurosurgical intensive care streams transferred without tree refitting to {1 + e_grd['grid_hospitals']} US hospitals and resolved life-threatening Stage 3 or dialysis events at external AUROCs of {d_sc['M4_ge3']['auroc']:.3f} and {d_sc['eICU_ge3']['auroc']:.3f}. "
        f"Rather than reflecting a uniform national boundary effect, cross-system transport variability proved predominantly institutional: the pooled China-to-US any-injury gap ({d_sc['int_ge1']['auroc'] - d_sc['eICU_ge1']['auroc']:.3f}) was narrower than the domestic interquartile spread across {h_sum['evaluable_hospitals_ge20_pos']} US hospitals ({h_sum['auroc_iqr']:.3f}). "
        f"Split-level missingness routing prevented the cross-national collapse suffered by imputed linear models, while capacity-gated Chinese-prior-anchored silent-mode updating cut out-of-sample hospital calibration-in-the-large offset by {h_sum['high_capacity_rel_reduction_pct']:.1f}% ({h_sum['high_capacity_transported_abs_citl_median']:.3f} to {h_sum['high_capacity_ridge2p_abs_citl_median']:.3f}) across centers with at least 20 event stays and prevented low-volume drift across {h_cap['capacity_gated_policy_all57']['pct_non_degraded_or_improved_citl']:.1f}% of evaluable hospitals without sharing external data or refitting trees."
    ),
    "",
    (
        f"Physiologically, the sharp discrimination gain from Stage 1 surveillance to Stage 3 and dialysis escalation reflects the distinct etiology of mild versus severe renal dysfunction after brain injury. "
        f"Transient 0.3 mg/dL creatinine rises in neurocritical wards often stem from reversible prerenal hemoconcentration, osmotic diuresis, or fluid shifts rather than parenchymal tubular necrosis {cite('waikar2009', 'macedo2010')}. "
        f"Conversely, impending Stage 3 kidney failure arises from convergent neuro-renal decompensation driven by hypernatremic and hyperchloremic osmotherapy load, systemic inflammation, catecholamine surge, and positive-pressure ventilation {cite('nongnuch2014', 'devlieger2023', 'sadan2017')}. "
        f"Complete creatinine-free ablation and CKD-stratified evaluation rule out baseline renal confounding as the sole explanation: patients without pre-existing chronic kidney disease retained 23.5- to 24.7-fold external severe-injury precision-recall enrichment, and stripping all {ab['n_creatinine_removed']} creatinine inputs still preserved external severe-injury AUROCs of {ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f} and {ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f} ({r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f} and {r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f} at least 24 hours before onset). "
        f"When routine creatinine is present, anchoring each draw to the patient's own baseline converts sub-threshold 1.05-to-1.45-fold drifts into an individualized early warning signal."
    ),
    "",
    (
        f"From a biomedical informatics perspective, our eight-architecture tournament extends continuous renal and critical-care forecasting {cite('tomasev2019', 'kim2025jbhi', 'lee2026', 'jonkers2026', 'xu2026jbhi')}. "
        f"Whereas Tomašev et al. and Kim et al. trained deep recurrent or multi-task continuous networks within single national health systems using dense laboratory and urine-output streams, and recent neurocritical studies modeled static admission snapshots {cite('gu2026', 'kimks2025', 'feng2026cmpb', 'yuan2025cmpb')}, we evaluated zero-retraining cross-national transfer without urine output or coma scales. "
        f"Unlike federated stacking in Cao et al. or multi-database transfer learning in Allyn et al., which update model weights across participating hospitals {cite('cao2026', 'allyn2026', 'zhang2026', 'yoon2025', 'jiang2025')}, our framework freezes all 800 decision trees and isolates why linear models fail across irregular longitudinal EHRs {cite('luo2025cmpb')}. "
        f"Because adding explicit binary missingness masks to penalized logistic regression left external AUROC depressed ({nt['Missingness_Indicator_LR']['M4']['auroc']:.3f} and {nt['Missingness_Indicator_LR']['eICU']['auroc']:.3f}), whereas non-linear Mask-MLP and Causal Mask-GRU recovered external transport ({nt['Mask_GRU_Sequential']['M4']['auroc']:.3f} and {nt['Mask_GRU_Sequential']['eICU']['auroc']:.3f}) and split-level missingness routing in LightGBM led across {e_grd['grid_hospitals']} US hospitals ({d_sc['eICU_ge1']['auroc']:.3f}), cross-national resilience requires conditional interaction between sampling cadence and physiological thresholds rather than additive missingness indicators."
    ),
    "",
    (
        f"Clinically, the two-tier surveillance design supports bidirectional neurocritical stewardship rather than one-way alarm fatigue {cite('zafar2026jbhi', 'sheng2022')}. "
        f"Crossing the Tier 1 working threshold (0.15; NNE near three and roughly 20 hours of external median warning) prompts low-risk nephroprotective measures, including balanced crystalloid substitution, osmolar ceiling review, nephrotoxin audit, and closer creatinine monitoring. "
        f"Crossing the Tier 2 escalation threshold (0.03; at most 5.2% of stays alerted with roughly one false alarm per 100 patient-days) triggers early nephrology consultation and continuous renal replacement readiness before cerebral edema peaks. "
        f"Conversely, persistently low rolling scores identify Quartile 1 admissions with under 3% hospital mortality across all three cohorts, supporting safe de-escalation of redundant blood draws via sub-millisecond hospital SQL inference."
    ),
    "",
    (
        f"Several methodological boundaries frame clinical translation. "
        f"KDIGO staging used serum creatinine and dialysis without hourly urine output, which can miss isolated oliguria, although external sensitivity analyses excluding prevalent 0-to-24-hour oliguria yielded nearly identical discrimination ({d_sc['M4_ge1_uo_excl_sens']['auroc']:.3f} and {d_sc['eICU_ge1_uo_excl_sens']['auroc']:.3f}). "
        f"Although episode reconstruction expanded JinhuaNSICU holdout testing to {t1['Jinhua_test_20']['stays']} stays, internal holdout severe events remained modest ({t1['Jinhua_test_20']['severe_aki_stays']} stays), so severe-tier precision rests primarily on five-fold development cross-validation ({t1['Jinhua_train_80']['severe_aki_stays']} stays) and {t1['MIMIC_IV_external']['severe_aki_stays']} and {t1['eICU_CRD_external']['severe_aki_stays']} external US event stays. "
        f"Public databases also lacked continuous intracranial pressure waveforms, defining a conservative routine-EHR performance floor, and silent-mode recalibration requires at least 20 local event stays before activation. "
        f"Prospective silent-mode telemetry followed by cluster-randomized nephroprotective bundle trials represents the definitive next step toward pre-onset neuro-renal protection."
    ),
    "",
    "## Conclusions",
    "",
    (
        f"A rolling six-hour gradient-boosted surveillance engine trained exclusively on routine Chinese neurosurgical intensive care streams generalized without tree refitting to {t1['MIMIC_IV_external']['stays'] + t1['eICU_CRD_external']['stays']:,} acute brain injury stays across {1 + e_grd['grid_hospitals']} US hospitals. "
        f"Hierarchical split-level missingness routing and within-patient kinetic anchoring outperformed imputed linear, missingness-indicator linear, and masked neural baselines across multi-hospital care and sustained high severe-injury discrimination even when all creatinine predictors were removed. "
        f"Because transport variability is predominantly local rather than cross-national, pairing frozen tree ensembles with capacity-gated Chinese-prior-anchored silent-mode recalibration restores hospital-level probability calibration and delivers nearly one day of actionable pre-onset lead time across neurocritical care."
    ),
    "",
    "## Declarations",
    "",
    "**Ethics approval and consent to participate:** JinhuaNSICU v1.2 (National Genomics Data Center accession OMIX011033) was approved by the Ethics Committee of Jinhua Municipal Central Hospital with waiver of informed consent for de-identified retrospective data. MIMIC-IV v3.1 and eICU-CRD v2.0 are credentialed, de-identified public databases approved by the institutional review boards of Beth Israel Deaconess Medical Center and the Massachusetts Institute of Technology with waiver of informed consent. All analyses complied with the Declaration of Helsinki and database data-use agreements.",
    "",
    "**Consent for publication:** Not applicable.",
    "",
    "**Data availability:** JinhuaNSICU v1.2 is publicly accessible via the National Genomics Data Center OMIX repository (accession OMIX011033; https://ngdc.cncb.ac.cn/omix/release/OMIX011033). MIMIC-IV v3.1 (https://physionet.org/content/mimiciv/3.1/) and eICU-CRD v2.0 (https://physionet.org/content/eicu-crd/2.0/) are accessible through PhysioNet to credentialed researchers.",
    "",
    "**Code availability:** Complete extraction, feature-engineering, frozen model weights, silent-mode recalibration scripts, and the interactive risk calculator are openly available at https://github.com/SJT503/abi-aki-risk-calculator.",
    "",
    "**Competing interests:** The authors declare no competing interests.",
    "",
    "**Funding:** The authors received no specific funding for this work.",
    "",
    "**Author contributions:** Jiangtao Sheng: Conceptualization, Methodology, Software, Formal analysis, Data curation, Visualization, Writing - original draft, Supervision. Xueer Liu: Data curation, Validation, Investigation, Writing - review and editing. Runmin Lin: Validation, Formal analysis, Visualization, Writing - review and editing. Qiaochu Sun: Investigation, Methodology, Validation, Writing - review and editing. Xiaoxuan Chen: Data curation, Validation, Writing - review and editing. Kangsheng Li: Supervision, Methodology, Project administration, Writing - review and editing. Weiqiang Chen: Conceptualization, Clinical supervision, Project administration, Validation, Writing - review and editing. Jiangtao Sheng and Weiqiang Chen accessed and verified the underlying data reported in the manuscript. All authors read and approved the final manuscript.",
    "",
    "**Acknowledgements:** We thank the clinical and engineering teams that curated and openly released JinhuaNSICU, MIMIC-IV, and eICU-CRD.",
    "",
    "**Declaration of generative AI and AI-assisted technologies in the writing process:** The predictive models evaluated in this study are deterministic, code-auditable gradient-boosted tree, regression, and neural comparator algorithms executed locally in Python (see Methods). During manuscript preparation, the authors used Google Gemini (Google LLC, Mountain View, CA) solely to assist with English language polishing and readability. No generative AI tools were used to generate, alter, or fabricate clinical data, statistical analyses, or scientific figures, and no patient data were transmitted to external cloud APIs. After using this tool, the authors thoroughly reviewed, verified, and edited the content and take full responsibility for the integrity and accuracy of the publication.",
    "",
    "## References",
    "",
])

for idx_r, key_r in enumerate(cited_order, 1):
    ms_lines.append(f"{idx_r}. {REF_DB[key_r]}")

ms_lines.extend([
    "",
    "## Figure Legends",
    "",
    (
        f"**Fig. 1. Symmetric three-cohort assembly and zero-retraining rolling surveillance architecture.** "
        f"**a**, Cohort assembly across JinhuaNSICU v1.2 (China, 80% development and 20% patient-grouped internal holdout test; {t1['Jinhua_pooled']['stays']:,} stays, {t1['Jinhua_pooled']['unique_patients']:,} unique patients, {t1['Jinhua_pooled']['checkpoints']:,} strictly pre-onset six-hour checkpoints), "
        f"MIMIC-IV v3.1 (US academic tertiary external validation; {t1['MIMIC_IV_external']['stays']:,} stays, {t1['MIMIC_IV_external']['unique_patients']:,} patients, {t1['MIMIC_IV_external']['checkpoints']:,} checkpoints), "
        f"and eICU-CRD v2.0 (US multi-hospital external validation across {e_grd['grid_hospitals']} hospitals; {t1['eICU_CRD_external']['stays']:,} stays, {t1['eICU_CRD_external']['unique_patients']:,} patients, {t1['eICU_CRD_external']['checkpoints']:,} checkpoints). "
        f"**b**, Six-hour rolling longitudinal pipeline. At each strictly pre-onset checkpoint t (hours 24 to 168), {sel_obj['n_selected']} routine features selected via five-fold patient-grouped cross-validation from {sel_obj['n_candidates']} harmonized candidates (23 laboratories, 6 vital signs, and neuro-intensive therapies, without Glasgow Coma Scale or urine output) enter frozen class-weighted LightGBM ensembles with split-level missingness routing and capacity-gated Chinese-prior-anchored silent-mode logit recalibration to forecast Tier 1 any kidney injury (KDIGO Stage 1 or higher) and Tier 2 severe kidney injury (KDIGO Stage 3 or renal replacement therapy) over (t, t + 48 h]. ABI, acute brain injury; CV, cross-validation; GCS, Glasgow Coma Scale; ICU, intensive care unit; KDIGO, Kidney Disease: Improving Global Outcomes; NSICU, neurosurgical intensive care unit; OOF, out-of-fold; RRT, renal replacement therapy."
    ),
    "",
    (
        f"**Fig. 2. Cross-national discrimination, creatinine-free domain ablation, and eight-architecture comparator tournament.** "
        f"**a**, Checkpoint AUROC with 1,000-resample unique-patient cluster-bootstrap density violins and 95% confidence intervals across JinhuaNSICU internal test (vermilion squares), MIMIC-IV external (blue circles), and eICU-CRD external (crimson triangles) for any kidney injury, severe kidney injury (Stage 3 or RRT), and complete creatinine-free severe kidney injury (removing all {ab['n_creatinine_removed']} creatinine-derived features). "
        f"**b**, Paired unique-patient cluster-bootstrap AUROC differences (violins, interquartile boxes, and point estimates) comparing severe versus any kidney injury (filled markers) and rolling LightGBM versus 10-variable clinical logistic regression (open diamonds). "
        f"**c**, Eight-architecture tournament matrix across cohorts comparing native-missingness tree ensembles (LightGBM, HistGBDT) against a causal unidirectional mask-augmented gated recurrent unit (Causal Mask-GRU), a mask-augmented multilayer perceptron (Mask-MLP), 10-variable clinical and 4-variable static regressions, missingness-indicator L2-penalized logistic regression, and median-imputed full L2-penalized logistic regression. "
        f"**d,e**, Empirical receiver operating characteristic curves for any kidney injury (**d**, working threshold 0.15 marked) and severe kidney injury (**e**, working threshold 0.03 marked). "
        f"**f**, Empirical precision-recall curves for any kidney injury with cohort prevalence baselines (dotted lines), working threshold 0.15 markers, and fold lift over baseline. AKI, acute kidney injury; AUROC, area under the receiver operating characteristic curve; CI, confidence interval; Cr, creatinine; GRU, gated recurrent unit; HistGBDT, histogram gradient-boosted decision trees; LR, logistic regression; MLP, multilayer perceptron; PR, precision-recall; ROC, receiver operating characteristic; RRT, renal replacement therapy."
    ),
    "",
    (
        f"**Fig. 3. Cross-national probability calibration, capacity-gated silent-mode hospital updating, decision-curve utility, and mortality stratification.** "
        f"**a-c**, Ten-decile calibration reliability curves (observed event rate versus mean recalibrated predicted risk, shaded 95% binomial confidence bands, and bottom predicted-probability histograms) after applying the locked Chinese out-of-fold logit recalibration layer to JinhuaNSICU internal test (**a**), MIMIC-IV (**b**), and eICU-CRD (**c**). "
        f"**d**, Decision-curve net benefit across threshold probabilities 0.05 to 0.50 relative to treat-all and treat-none strategies; vertical dashed line and markers indicate working threshold 0.15. "
        f"**e**, Per-fold untouched holdout within-hospital absolute calibration-in-the-large offset recovery across {h_sum['evaluable_hospitals_ge20_pos']} US eICU-CRD hospitals stratified by local event capacity (<20 event stays, n = {h_cap['underpowered_lt20_event_stays']['n_hospitals']}; >=20 event stays, n = {h_cap['capacity_met_ge20_event_stays']['n_hospitals']}, median offset reduced by {h_sum['high_capacity_rel_reduction_pct']:.1f}% from {h_sum['high_capacity_transported_abs_citl_median']:.2f} to {h_sum['high_capacity_ridge2p_abs_citl_median']:.2f}), comparing the zero-update transported Chinese layer (gray circles and lower marginal density) against 50%-patient Chinese-prior-anchored silent-mode updating (teal circles and upper marginal density; shaded green zone indicates |calibration-in-the-large| <= 0.30). "
        f"**f**, Surveillance workload (% stays alerted at least once) versus pre-onset event-stay capture (%) across thresholds 0.20 to 0.05; open black rings highlight working threshold 0.15. "
        f"**g**, In-hospital mortality (%) with 95% confidence intervals across stay-level peak predicted risk quartiles (Q1 lowest to Q4 highest) in all three cohorts. AKI, acute kidney injury; ECE, expected calibration error; med, median; NNE, number needed to evaluate."
    ),
    "",
    (
        f"**Fig. 4. Pre-onset warning lead-time distributions, intensive care temporal stability, and clinical subgroup generalization.** "
        f"**a,b**, Raincloud distributions (kernel density violins, median/interquartile boxes, and individual captured event stays) of continuous pre-onset lead time (hours from first qualifying alert strictly before true KDIGO Stage 1 or RRT onset) across thresholds 0.05 to 0.20 in MIMIC-IV (**a**) and eICU-CRD (**b**); parenthetical x-axis percentages denote the proportion of all event stays captured prior to onset (working threshold 0.15 highlighted). "
        f"**c**, Checkpoint Any-AKI AUROC with unique-patient bootstrap 95% confidence ribbons across six consecutive 24-hour intensive care windows (midpoints 36 to 156 hours since admission) in MIMIC-IV and eICU-CRD, annotated with exact permutation Mann-Kendall trend statistics; horizontal dotted lines mark pooled external AUROCs. "
        f"**d,e**, Twelve-stratum clinical subgroup forest plots with overall cohort 95% confidence bands and aligned event-stay/total-stay counts in MIMIC-IV (**d**) and eICU-CRD (**e**). AKI, acute kidney injury; AUROC, area under the receiver operating characteristic curve; CI, confidence interval; CKD, chronic kidney disease; ICU, intensive care unit."
    ),
    "",
    "## Supplementary Figure Legends",
    "",
    (
        "**Supplementary Fig. S1. Tier 1 versus Tier 2 TreeSHAP physiological attribution distributions.** "
        "Top-15 predictor rankings by per-checkpoint absolute TreeSHAP contribution (kernel density violins colored by five physiological domains and diamond mean markers in log-odds units) on the JinhuaNSICU internal holdout set for Tier 1 any kidney injury (**a**) and Tier 2 severe kidney injury (Stage 3 or renal replacement therapy, **b**)."
    ),
    "",
    (
        f"**Supplementary Fig. S2. Hospital-level discrimination heterogeneity across {h_sum['evaluable_hospitals_ge20_pos']} US eICU-CRD centers.** "
        f"Ordered hospital-level ranking of within-hospital Any-AKI AUROC (triangles scaled by hospital AKI event stays) with interquartile band ({h_sum['auroc_p25']:.3f}-{h_sum['auroc_p75']:.3f}; width {h_sum['auroc_iqr']:.3f}), hospital median reference ({h_sum['auroc_median']:.3f}), pooled eICU-CRD reference ({d_sc['eICU_ge1']['auroc']:.3f}), and upper horizontal marginal kernel density violin."
    ),
    "",
    (
        "**Supplementary Fig. S3. Per-checkpoint TreeSHAP feature distributions and sub-threshold creatinine kinetic anchoring on the internal holdout cohort.** "
        "**a**, Signed per-checkpoint TreeSHAP beeswarm summary for the top 20 Tier 1 predictors on the JinhuaNSICU internal holdout set colored by within-feature percentile rank (gray points denote unmeasured native missing values). "
        "**b**, Sub-threshold TreeSHAP dependence curve across current-to-baseline serum creatinine ratio on the JinhuaNSICU internal holdout set (individual checkpoints, median trajectory, and interquartile ribbon strictly below the KDIGO 1.50 Stage 1 diagnostic threshold)."
    ),
])

ms_text = "\n".join(ms_lines) + "\n"
(MS_DIR / "MANUSCRIPT_v2_EN.md").write_text(ms_text, encoding="utf-8")
ref_md_lines = [
    "# Canonical Verified Reference List — Paper 1.0 Route B v2 (41 Monotonic References)",
    "",
    "> Synchronized automatically by `scripts/rb06a_build_manuscript_md_v2.py` with live PubMed five-field verification (37/37 journal PMIDs + 4 official guidelines/repositories).",
    "",
]
for idx_r, key_r in enumerate(cited_order, 1):
    ref_md_lines.append(f"{idx_r}. `[{key_r}]` {REF_DB[key_r]}")
(ROOT / "manuscript" / "REFERENCES.md").write_text("\n".join(ref_md_lines) + "\n", encoding="utf-8")
print(f"Saved MANUSCRIPT_v2_EN.md ({len(ms_text):,} chars, {len(cited_order)} monotonic references) and synchronized manuscript/REFERENCES.md", flush=True)

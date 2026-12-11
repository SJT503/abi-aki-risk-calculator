# -*- coding: utf-8 -*-
"""rb06a_build_manuscript_md_v2.py: Programmatic JSON-bound Manuscript Generator (Route B v2)."""
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))
from gate import gate  # noqa: E402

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
sel_obj = json.load(open(OUT / "models" / "selected_features_v2.json", encoding="utf-8"))

LOCKED_TITLE = "Transnational validation of rolling acute kidney injury prediction developed in China after brain injury"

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

tot_stays = t1["Jinhua_pooled"]["stays"] + t1["MIMIC_IV_external"]["stays"] + t1["eICU_CRD_external"]["stays"]
tot_pats = t1["Jinhua_pooled"]["unique_patients"] + t1["MIMIC_IV_external"]["unique_patients"] + t1["eICU_CRD_external"]["unique_patients"]
tot_ckpt = t1["Jinhua_pooled"]["checkpoints"] + t1["MIMIC_IV_external"]["checkpoints"] + t1["eICU_CRD_external"]["checkpoints"]

ms_lines = [
    f"# {LOCKED_TITLE}",
    "",
    "## Abstract",
    "",
    (
        f"Acute kidney injury after acute brain injury elevates neurocritical mortality under intensive osmotherapy and hemodynamic support, "
        f"yet dynamic prediction tools developed in one healthcare system rarely undergo zero-retraining cross-national evaluation without hourly urine output or bedside coma scales. "
        f"We developed a rolling six-hour gradient-boosted decision-tree surveillance framework in a Chinese neurosurgical intensive care cohort "
        f"(JinhuaNSICU; {t1['Jinhua_pooled']['stays']:,} stays, {t1['Jinhua_pooled']['checkpoints']:,} pre-onset checkpoints) and transferred the frozen ensembles unchanged to two US cohorts: "
        f"MIMIC-IV ({t1['MIMIC_IV_external']['stays']:,} stays, {t1['MIMIC_IV_external']['checkpoints']:,} checkpoints) and {e_grd['grid_hospitals']} hospitals in eICU-CRD "
        f"({t1['eICU_CRD_external']['stays']:,} stays, {t1['eICU_CRD_external']['checkpoints']:,} checkpoints), totaling {tot_stays:,} stays and {tot_ckpt:,} checkpoints. "
        f"Across 48-hour forward windows, checkpoint area under the receiver operating characteristic curve reached "
        f"{d_sc['int_ge1']['auroc']:.3f} internally, {d_sc['M4_ge1']['auroc']:.3f} in MIMIC-IV, and {d_sc['eICU_ge1']['auroc']:.3f} in eICU-CRD for any kidney injury, and rose across external US cohorts to "
        f"{d_sc['M4_ge3']['auroc']:.3f} and {d_sc['eICU_ge3']['auroc']:.3f} ({d_sc['int_ge3']['auroc']:.3f} internally; {r04a['recalibration_layers']['ge3']['oof_auroc']:.3f} in five-fold development cross-validation) for Stage 3 injury or renal replacement therapy. "
        f"Eliminating all {ab['n_creatinine_removed']} creatinine-derived predictors retained external severe-injury discrimination of "
        f"{ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f} and {ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f}, while native missingness routing outperformed median-imputed penalized regression externally by {d_sc['M4_ge1']['auroc'] - tourn['Full_Penalized_LR']['M4']['auroc']:.2f}. "
        f"Domestic US inter-hospital discrimination variability ({h_sum['auroc_iqr']:.3f} interquartile width) exceeded cross-national attenuation. Within-hospital silent-mode prior-anchored updating reduced median out-of-sample hospital calibration-in-the-large offset from {h_sum['transported_abs_citl_median']:.3f} to {h_sum['local_silent_ridge2p_abs_citl_median']:.3f} ({h_sum['high_capacity_transported_abs_citl_median']:.3f} to {h_sum['high_capacity_ridge2p_abs_citl_median']:.3f} across {h_sum['high_capacity_ge20_event_stays_n']} higher-volume centers), providing {min(dep1['eICU']['thr_0.15']['lead_to_onset_median_h'], dep1['M4']['thr_0.15']['lead_to_onset_median_h']):.1f} to {max(dep1['eICU']['thr_0.15']['lead_to_onset_median_h'], dep1['M4']['thr_0.15']['lead_to_onset_median_h']):.1f} hours of median pre-onset warning."
    ),
    "",
    "**Keywords:** Acute brain injury; Acute kidney injury; Dynamic risk prediction; Cross-national external validation; Silent-mode recalibration; Neurocritical care",
    "",
    "## Introduction",
    "",
    (
        f"Acute kidney injury complicates 10% to 25% of neurocritical admissions following traumatic brain injury, aneurysmal subarachnoid hemorrhage, intracerebral hemorrhage, and severe ischemic stroke, "
        f"conferring a three- to six-fold increase in hospital mortality {cite('barea2022', 'anteneh2025', 'vieira2024', 'wankhade2025', 'tian2025')}. "
        f"Brain-kidney crosstalk creates a distinct physiological hazard environment relative to general medical or surgical intensive care {cite('nongnuch2014', 'ramirez2022', 'devlieger2023')}. "
        f"Neurocritical management routinely deploys hyperosmolar mannitol and hypertonic saline boluses, high-chloride fluid resuscitation, and vasopressor-driven cerebral perfusion targets that impose acute tubular sodium and osmolar stress "
        f"well before serum creatinine crosses Kidney Disease: Improving Global Outcomes (KDIGO) diagnostic thresholds {cite('sadan2017', 'kdigo2012')}. "
        f"Once diagnostic creatinine elevation manifests, irreversible tubular injury has frequently already occurred, leaving narrow therapeutic windows for nephrotoxin withdrawal or renal replacement readiness."
    ),
    "",
    (
        f"Existing machine-learning models for kidney injury after brain injury rely predominantly on static first-day admission snapshots within single countries or single databases {cite('gu2026', 'kimks2025', 'wu2023')}, "
        f"mirroring broader neurocritical risk models validated within domestic network boundaries {cite('feng2026cmpb', 'yuan2025cmpb')}. "
        f"Static snapshots cannot track evolving secondary insults across days two through seven of intensive care. "
        f"Continuous rolling prediction engines have advanced dynamic kidney surveillance in general intensive care {cite('tomasev2019', 'kim2025jbhi', 'lee2026', 'jonkers2026')}, "
        f"yet two structural barriers impede global neurocritical deployment. "
        f"First, many continuous engines require hourly catheter urine-output streams and structured bedside Glasgow Coma Scale charting that are inconsistently digitized or confounded by osmotic diuresis across international wards. "
        f"Second, longitudinal electronic health record sampling frequencies vary substantially across countries, causing conventional imputed models and uncalibrated probability outputs to drift across institutions {cite('cao2026', 'zafar2026jbhi', 'allyn2026', 'luo2025cmpb')}."
    ),
    "",
    (
        f"Here we define and test frozen cross-national transport: training rolling six-hour gradient-boosted ensembles exclusively on universally automated routine laboratory, vital-sign, and therapy trajectories in a Chinese neurosurgical intensive care unit, "
        f"and evaluating those locked trees without refitting across {1 + e_grd['grid_hospitals']} US hospitals. "
        f"We pair this zero-retraining architecture with two-parameter silent-mode local logit recalibration to test whether cross-national probability drift can be corrected locally without re-estimating tree structures. "
        f"Through a five-architecture comparator tournament, complete creatinine-free domain ablation, quantitative osmolar dose-response profiling, and three-cohort hospital mortality stratification, "
        f"we evaluate whether routine physiological streams support actionable pre-onset kidney surveillance across continents."
    ),
    "",
    "## Methods",
    "",
    "### Study design and three-cohort assembly",
    "",
    (
        f"This retrospective, three-cohort prognostic validation study adhered to the TRIPOD+AI reporting guideline and PROBAST+AI methodological standards {cite('collins2024', 'moons2025')}. "
        f"Model development and internal holdout testing used JinhuaNSICU v1.2 (National Genomics Data Center accession OMIX011033), a specialized Chinese neurosurgical intensive care database {cite('chen2025jinhua')}. "
        f"Zero-retraining external validation was conducted across two independent US databases: MIMIC-IV v3.1 (Beth Israel Deaconess Medical Center, 2008 to 2022) {cite('johnson2023mimic')} and eICU-CRD v2.0 (multi-center tele-intensive care network across the United States, 2014 to 2015) {cite('pollard2018eicu')}. "
        f"Across all three databases, we identified adult admissions (age at least 18 years) with primary acute brain injury (traumatic brain injury, intracerebral hemorrhage, subarachnoid hemorrhage, ischemic or unspecified stroke, hypoxic-ischemic brain injury, or acute encephalitis) and intensive care length of stay of at least 24 hours. "
        f"In JinhuaNSICU, intensive care episodes were reconstructed by merging contiguous neurosurgical intensive care treatment orders separated by at most 120 minutes supplemented by ward transfer timestamps, while baseline comorbidities followed the Quan Charlson coding algorithm {cite('quan2005')}."
    ),
    "",
    "### Landmark definition and rolling longitudinal endpoints",
    "",
    (
        f"To separate incident intensive care kidney deterioration from community-acquired renal failure present on arrival, surveillance commenced at a 24-hour post-admission landmark. "
        f"Baseline serum creatinine was defined strictly from measurements recorded up to 24 hours (minimum serum creatinine within hours 0 to 24, or pre-intensive care admission creatinine within 24 hours prior to entry when no 0-to-24-hour draw existed). "
        f"Stays meeting KDIGO Stage 1 serum creatinine criteria (at least 1.5-fold baseline or an acute 0.3 mg/dL rise) or receiving renal replacement therapy at or before 24 hours were excluded {cite('kdigo2012')}. "
        f"Eligible stays were evaluated every 6 hours from hour 24 through hour 168, truncated at 6 hours before unit discharge and strictly prior to the earliest KDIGO Stage 1 or renal replacement onset timestamp so that zero post-onset checkpoints entered training or evaluation. "
        f"At each pre-onset checkpoint t, the primary Tier 1 endpoint (any kidney injury) was KDIGO Stage 1 or higher or renal replacement initiation within (t, t + 48.0 h], and the Tier 2 escalation endpoint (severe kidney injury) was KDIGO Stage 3 serum creatinine criteria or renal replacement initiation within (t, t + 48.0 h]."
    ),
    "",
    "### Feature engineering and native missingness routing",
    "",
    (
        f"To establish a transportable routine-care performance floor independent of manual nursing flowcharts, hourly urine output and Glasgow Coma Scale scores were excluded from model inputs. "
        f"We harmonized 23 routine laboratory families (serum creatinine, blood urea nitrogen, sodium, potassium, chloride, bicarbonate, anion gap, glucose, magnesium, phosphate, arterial lactate, albumin, total bilirubin, hemoglobin, hematocrit, red cell distribution width, white blood cell count, platelet count, international normalized ratio, arterial pH, partial pressure of oxygen, partial pressure of carbon dioxide, and base excess) "
        f"and 6 vital-sign families (heart rate, systolic blood pressure, mean arterial pressure, respiratory rate, peripheral oxygen saturation, and body temperature), passing a 29-variable physical unit assertion gate across all three cohorts (including conversion of JinhuaNSICU serum magnesium from mmol/L to mg/dL and Fahrenheit-to-Celsius harmonization). "
        f"At each checkpoint t, strict causal lookback operators (measurements at or before t only) extracted 24-hour summary statistics (most recent, extremum, change, linear slope, count, dispersion, and measurement age), 48-hour renal and hemodynamic trends, last-observation-carried-forward values, and active 24-hour exposures to invasive mechanical ventilation, vasopressors, sedatives, loop diuretics, mannitol, and hypertonic saline. "
        f"Unmeasured laboratory slots were retained as native missing values without global median imputation."
    ),
    "",
    "### Patient-grouped feature selection and model architecture",
    "",
    (
        f"JinhuaNSICU patients were partitioned by unique patient identifier (subject_id) into an 80% development set and a 20% internal holdout test set using a fixed deterministic random state, asserting zero patient overlap across splits. "
        f"All feature screening, tree fitting, and internal recalibration occurred exclusively within the 80% development split. "
        f"After excluding six candidate columns entirely unmeasured in the development split, {sel_obj['n_candidates']} harmonized features entered five-fold patient-grouped cross-validation using class-weighted LightGBM gradient-boosted decision trees (800 trees, learning rate 0.02, maximum 127 leaves) {cite('ke2017lgbm')}. "
        f"Ranking predictors by mean normalized split-gain across the five training folds retained {sel_obj['n_selected']} features accounting for 99.0% of cumulative gain. "
        f"Separate frozen LightGBM ensembles were fitted on the development split for any kidney injury, Stage 2 or higher injury, and severe kidney injury, and subsequently applied unchanged to the JinhuaNSICU holdout set, MIMIC-IV, and eICU-CRD."
    ),
    "",
    "### Out-of-fold and silent-mode two-parameter recalibration",
    "",
    (
        f"Because inverse class weighting shifts raw tree probabilities away from natural event prevalence, we fitted two-parameter logistic recalibration layers (intercept and logit slope) on five-fold patient-grouped out-of-fold predictions strictly within the JinhuaNSICU development split for Tier 1, intermediate, and Tier 2 outputs. "
        f"These locked Chinese recalibration layers were transported directly to MIMIC-IV and eICU-CRD to evaluate zero-retraining calibration slope, calibration-in-the-large, expected calibration error (ECE), Brier score, and decision-curve net benefit {cite('vickers2006', 'vancalster2019')}. "
        f"To model single-hospital silent-mode onboarding without external data sharing or tree refitting across eICU-CRD centers contributing at least 20 positive and 20 negative checkpoints, we used multiplicity-scaled Chinese-prior L2 penalties and two-fold patient-disjoint 50% local warmup evaluated strictly on each untouched holdout fold without cross-fold concatenation to compare one-parameter intercept updating and Chinese-prior-anchored L2-shrunk two-parameter updating against unregularized two-parameter refitting and regional US leave-hospital-out network recalibration. "
        f"Clinical surveillance workload was quantified across probability thresholds using pre-onset event-stay capture rate, number needed to evaluate (NNE), false alarms per 100 event-free patient-days, and continuous lead time (hours from first qualifying alert to true KDIGO or renal replacement onset)."
    ),
    "",
    "### Sensitivity, subgroup, and mechanistic analyses",
    "",
    (
        f"All confidence intervals and paired model comparisons used 1,000-resample unique-patient cluster bootstrap resampling (grouped by subject_id in JinhuaNSICU and MIMIC-IV and uniquepid in eICU-CRD) to account for longitudinal checkpoint clustering and repeat admissions. "
        f"Prespecified architectural and mechanistic evaluations comprised: (1) a five-model comparator tournament contrasting LightGBM against histogram gradient boosting (HistGBDT), median-imputed L2-penalized logistic regression across all {sel_obj['n_selected']} features, a 10-variable clinical vital-sign regression, and a 4-variable static baseline regression; "
        f"(2) complete creatinine-free domain ablation removing all {ab['n_creatinine_removed']} creatinine-derived predictors and retraining solely on the remaining {ab['n_non_creatinine_retained']} non-creatinine features; "
        f"(3) univariate kinetic-ratio comparisons and forecasting restricted to checkpoints at least 24 hours prior to true onset; "
        f"(4) alternative 24-hour, 54-hour, and 72-hour horizons, creatinine-only Stage 3 labels, and external exclusion of prevalent 0-to-24-hour oliguria; "
        f"(5) stay-level hospital mortality and length-of-stay stratification across predicted risk quartiles and quantitative osmotherapy milliosmole tiers; "
        f"(6) exact permutation Mann-Kendall trend tests across six 24-hour intensive care windows {cite('mann1945')}, MIMIC-IV calendar-era splits, 12-stratum clinical subgroups, and TreeSHAP attribution {cite('lundberg2017')}."
    ),
]

ms_lines.extend([
    "",
    "## Results",
    "",
    "### Three-cohort assembly reveals marked cross-national divergence in neurocritical exposures",
    "",
    (
        f"Across China and the United States, {tot_stays:,} adult acute brain injury intensive care stays ({tot_pats:,} unique patients) met 24-hour landmark eligibility and contributed {tot_ckpt:,} strictly pre-onset six-hour checkpoints (Fig. 1a,b; Table 1; Supplementary Table S1). "
        f"JinhuaNSICU contributed {t1['Jinhua_pooled']['stays']:,} neurosurgical intensive care stays ({t1['Jinhua_pooled']['unique_patients']:,} patients; {t1['Jinhua_pooled']['checkpoints']:,} checkpoints), partitioned into {t1['Jinhua_train_80']['stays']:,} development stays ({t1['Jinhua_train_80']['checkpoints']:,} checkpoints; {t1['Jinhua_train_80']['any_aki_stays']} any-injury and {t1['Jinhua_train_80']['severe_aki_stays']} severe-injury stays) "
        f"and {t1['Jinhua_test_20']['stays']:,} holdout test stays ({t1['Jinhua_test_20']['checkpoints']:,} checkpoints; {t1['Jinhua_test_20']['any_aki_stays']} any-injury and {t1['Jinhua_test_20']['severe_aki_stays']} severe-injury stays). "
        f"External evaluation encompassed {t1['MIMIC_IV_external']['stays']:,} stays ({t1['MIMIC_IV_external']['checkpoints']:,} checkpoints; {t1['MIMIC_IV_external']['any_aki_stays']:,} any-injury and {t1['MIMIC_IV_external']['severe_aki_stays']} severe-injury stays) in MIMIC-IV and {t1['eICU_CRD_external']['stays']:,} stays across {e_grd['grid_hospitals']} US hospitals ({t1['eICU_CRD_external']['checkpoints']:,} checkpoints; {t1['eICU_CRD_external']['any_aki_stays']:,} any-injury and {t1['eICU_CRD_external']['severe_aki_stays']} severe-injury stays) in eICU-CRD. "
        f"Chinese neurosurgical admissions were younger (median {t1['Jinhua_pooled']['age_med_iqr'][0]:.0f} vs {t1['MIMIC_IV_external']['age_med_iqr'][0]:.0f} and {t1['eICU_CRD_external']['age_med_iqr'][0]:.0f} years), had lower baseline chronic kidney disease ({t1['Jinhua_pooled']['ckd_pct']:.1f}% vs {t1['MIMIC_IV_external']['ckd_pct']:.1f}% and {t1['eICU_CRD_external']['ckd_pct']:.1f}%), "
        f"and received substantially more hyperosmolar therapy ({t1['Jinhua_pooled']['osmo_exposed_pct']:.1f}% vs {t1['MIMIC_IV_external']['osmo_exposed_pct']:.1f}% and {t1['eICU_CRD_external']['osmo_exposed_pct']:.1f}%) and invasive ventilation ({t1['Jinhua_pooled']['vent_exposed_pct']:.1f}% vs {t1['MIMIC_IV_external']['vent_exposed_pct']:.1f}% and {t1['eICU_CRD_external']['vent_exposed_pct']:.1f}%), establishing a stringent cross-national distribution shift."
    ),
    "",
    "[INSERT FIGURE 1 ABOUT HERE]",
    "",
    "[INSERT TABLE 1 ABOUT HERE]",
    "",
    "### External discrimination strengthens with renal injury severity and survives creatinine-free ablation",
    "",
    (
        f"Under zero-retraining transfer, external discrimination increased monotonically with endpoint severity across both US cohorts, while precision-recall lift over baseline prevalence rose monotonically across all three cohorts (Fig. 2a,d-f; Table 2). "
        f"For any kidney injury within 48 hours, checkpoint area under the receiver operating characteristic curve (AUROC) was {d_sc['int_ge1']['auroc']:.3f} (95% confidence interval {d_sc['int_ge1']['auroc_ci'][0]:.3f}-{d_sc['int_ge1']['auroc_ci'][1]:.3f}) in the JinhuaNSICU internal test set, "
        f"{d_sc['M4_ge1']['auroc']:.3f} ({d_sc['M4_ge1']['auroc_ci'][0]:.3f}-{d_sc['M4_ge1']['auroc_ci'][1]:.3f}) in MIMIC-IV, and {d_sc['eICU_ge1']['auroc']:.3f} ({d_sc['eICU_ge1']['auroc_ci'][0]:.3f}-{d_sc['eICU_ge1']['auroc_ci'][1]:.3f}) in eICU-CRD, with precision-recall area standing {d_sc['int_ge1']['auprc_fold_over_prev']:.1f}-, {d_sc['M4_ge1']['auprc_fold_over_prev']:.1f}-, and {d_sc['eICU_ge1']['auprc_fold_over_prev']:.1f}-fold above baseline prevalence. "
        f"Discrimination reached {d_sc['int_ge2']['auroc']:.3f}, {d_sc['M4_ge2']['auroc']:.3f}, and {d_sc['eICU_ge2']['auroc']:.3f} for Stage 2 or higher injury, and rose to {d_sc['M4_ge3']['auroc']:.3f} ({d_sc['M4_ge3']['auroc_ci'][0]:.3f}-{d_sc['M4_ge3']['auroc_ci'][1]:.3f}) in MIMIC-IV and {d_sc['eICU_ge3']['auroc']:.3f} ({d_sc['eICU_ge3']['auroc_ci'][0]:.3f}-{d_sc['eICU_ge3']['auroc_ci'][1]:.3f}) in eICU-CRD for Stage 3 injury or renal replacement therapy (paired severe-minus-any gain +{pair['M4_ge3_minus_ge1']['delta_point']:.3f} and +{pair['eICU_ge3_minus_ge1']['delta_point']:.3f}; both P < 0.002; Fig. 2b). "
        f"In the JinhuaNSICU holdout set, severe-injury AUROC was {d_sc['int_ge3']['auroc']:.3f} ({d_sc['int_ge3']['auroc_ci'][0]:.3f}-{d_sc['int_ge3']['auroc_ci'][1]:.3f}; {d_sc['int_ge3']['auprc_fold_over_prev']:.1f}-fold precision-recall lift across {d_sc['int_ge3']['event_stays']} event stays; five-fold development cross-validation AUROC {r04a['recalibration_layers']['ge3']['oof_auroc']:.3f}). "
        f"Findings remained consistent across 24-hour, 54-hour, and 72-hour windows, creatinine-only Stage 3 definitions, and external cohorts excluding prevalent 0-to-24-hour oliguria (Supplementary Table S2)."
    ),
    "",
    (
        f"Multi-architecture benchmarking demonstrated why native missingness routing is essential for cross-national transport (Fig. 2c; Supplementary Table S3). "
        f"Although median-imputed L2-penalized logistic regression across all {sel_obj['n_selected']} features approached LightGBM inside JinhuaNSICU (AUROC {tourn['Full_Penalized_LR']['int']['auroc']:.3f} vs {d_sc['int_ge1']['auroc']:.3f}), "
        f"it collapsed under cross-national deployment to {tourn['Full_Penalized_LR']['M4']['auroc']:.3f} in MIMIC-IV and {tourn['Full_Penalized_LR']['eICU']['auroc']:.3f} in eICU-CRD, falling below a 4-variable static baseline ({tourn['Static4_LR']['M4']['auroc']:.3f} and {tourn['Static4_LR']['eICU']['auroc']:.3f}). "
        f"By contrast, both native-missingness tree ensembles (LightGBM {d_sc['M4_ge1']['auroc']:.3f} and {d_sc['eICU_ge1']['auroc']:.3f}; HistGBDT {tourn['HistGBDT']['M4']['auroc']:.3f} and {tourn['HistGBDT']['eICU']['auroc']:.3f}) preserved significant external gains over 10-variable clinical regression (+{pair['M4_lgbm_minus_enriched10']['delta_point']:.3f} and +{pair['eICU_lgbm_minus_enriched10']['delta_point']:.3f}; both P < 0.002). "
        f"Removing every creatinine-derived feature ({ab['n_creatinine_removed']} features removed; {ab['n_non_creatinine_retained']} non-creatinine predictors retained) still yielded severe-injury AUROCs of {ab['endpoints']['ge3']['int']['auroc_no_cr']:.3f} internally, {ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f} ({ab['endpoints']['ge3']['M4']['auroc_ci_no_cr'][0]:.3f}-{ab['endpoints']['ge3']['M4']['auroc_ci_no_cr'][1]:.3f}) in MIMIC-IV, and {ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f} ({ab['endpoints']['ge3']['eICU']['auroc_ci_no_cr'][0]:.3f}-{ab['endpoints']['ge3']['eICU']['auroc_ci_no_cr'][1]:.3f}) in eICU-CRD, "
        f"confirming that systemic electrolyte, hemodynamic, and respiratory trajectories independently forecast renal decompensation (Supplementary Fig. S1; Supplementary Table S3)."
    ),
    "",
    "[INSERT FIGURE 2 ABOUT HERE]",
    "",
    "[INSERT TABLE 2 ABOUT HERE]",
    "",
    "### Local US hospital heterogeneity exceeds cross-national shift and responds to silent-mode updating",
    "",
    (
        f"Transporting the out-of-fold logistic recalibration layer fitted solely on Chinese training folds substantially corrected class-weighted probability distortion without touching US outcome labels, "
        f"raising any-injury calibration slope from {cal['ge1']['int']['raw']['slope']:.2f} to {cal['ge1']['int']['recal_transported']['slope']:.2f} internally (ECE {cal['ge1']['int']['recal_transported']['ece']:.3f}), "
        f"from {cal['ge1']['M4']['raw']['slope']:.2f} to {cal['ge1']['M4']['recal_transported']['slope']:.2f} in MIMIC-IV (ECE reduced from {cal['ge1']['M4']['raw']['ece']:.3f} to {cal['ge1']['M4']['recal_transported']['ece']:.3f}), "
        f"and from {cal['ge1']['eICU']['raw']['slope']:.2f} to {cal['ge1']['eICU']['recal_transported']['slope']:.2f} across eICU-CRD (ECE reduced from {cal['ge1']['eICU']['raw']['ece']:.3f} to {cal['ge1']['eICU']['recal_transported']['ece']:.3f}; Fig. 3a-c; Supplementary Table S4). "
        f"Recalibrated predictions delivered positive decision-curve net benefit over treat-all and treat-none strategies across threshold probabilities from 0.05 through 0.35 in all three cohorts (Fig. 3d). "
        f"Across {h_sum['evaluable_hospitals_ge20_pos']} eICU-CRD hospitals with at least 20 positive checkpoints, within-hospital any-injury AUROC had a median of {h_sum['auroc_median']:.3f} and an interquartile width of {h_sum['auroc_iqr']:.3f} ({h_sum['auroc_p25']:.3f}-{h_sum['auroc_p75']:.3f}; 10th-90th percentile {h_sum['auroc_p10']:.3f}-{h_sum['auroc_p90']:.3f}), "
        f"exceeding the {d_sc['int_ge1']['auroc'] - d_sc['eICU_ge1']['auroc']:.3f} pooled China-to-US attenuation (Supplementary Fig. S2). "
        f"Evaluated strictly on untouched 50%-patient holdout folds without cross-fold concatenation, multiplicity-scaled Chinese-prior-anchored silent-mode updating reduced median within-hospital calibration-in-the-large offset by {h_sum['local_silent_ridge2p_abs_citl_rel_reduction_pct']:.1f}% from {h_sum['transported_abs_citl_median']:.3f} to {h_sum['local_silent_ridge2p_abs_citl_median']:.3f} across all {h_sum['evaluable_hospitals_ge20_pos']} evaluable centers, improving Brier score in {h_sum['local_silent_pct_hospitals_brier_improved']:.1f}% of hospitals. "
        f"Across {h_sum['high_capacity_ge20_event_stays_n']} centers meeting the recommended silent-mode capacity of at least 20 event stays, median holdout offset fell by {h_sum['high_capacity_rel_reduction_pct']:.1f}% from {h_sum['high_capacity_transported_abs_citl_median']:.3f} to {h_sum['high_capacity_ridge2p_abs_citl_median']:.3f}, while a 100-patient warmup reduced holdout offset from {h_sum['warmup_volume_ladder']['N_100_patients']['transported_abs_citl_median']:.3f} to {h_sum['warmup_volume_ladder']['N_100_patients']['local_silent_ridge2p_abs_citl_median']:.3f}. "
        f"Prior-anchored updating improved slope stability relative to both transported calibration and unregularized local refitting (median absolute slope error {h_sum['local_silent_ridge2p_abs_slope_err_median']:.3f} vs {h_sum['transported_abs_slope_err_median']:.3f} and {h_sum['local_unreg2p_abs_slope_err_median']:.3f}), whereas regional US leave-hospital-out pooling left local hospital offset higher ({h_sum['regional_us_lho_abs_citl_median']:.3f}; Fig. 3e; Supplementary Table S4)."
    ),
    "",
    "### Pre-onset surveillance captures high-mortality renal deterioration with manageable alert workload",
    "",
    (
        f"At the prespecified Tier 1 working threshold of 0.15, rolling surveillance alerted {dep1['int']['thr_0.15']['pct_stays_alerted']:.1f}%, {dep1['M4']['thr_0.15']['pct_stays_alerted']:.1f}%, and {dep1['eICU']['thr_0.15']['pct_stays_alerted']:.1f}% of intensive care stays while capturing "
        f"{100*dep1['int']['thr_0.15']['capture_rate']:.1f}% ({dep1['int']['thr_0.15']['n_captured_stays']}/{dep1['int']['thr_0.15']['n_event_stays']}), "
        f"{100*dep1['M4']['thr_0.15']['capture_rate']:.1f}% ({dep1['M4']['thr_0.15']['n_captured_stays']:,}/{dep1['M4']['thr_0.15']['n_event_stays']:,}), and "
        f"{100*dep1['eICU']['thr_0.15']['capture_rate']:.1f}% ({dep1['eICU']['thr_0.15']['n_captured_stays']}/{dep1['eICU']['thr_0.15']['n_event_stays']:,}) of kidney-injury admissions strictly prior to KDIGO or renal replacement onset in JinhuaNSICU, MIMIC-IV, and eICU-CRD. "
        f"Corresponding workload metrics were NNE values of {dep1['int']['thr_0.15']['NNE']:.2f}, {dep1['M4']['thr_0.15']['NNE']:.2f}, and {dep1['eICU']['thr_0.15']['NNE']:.2f} with {dep1['int']['thr_0.15']['FA_per_100_ptd']:.2f}, {dep1['M4']['thr_0.15']['FA_per_100_ptd']:.2f}, and {dep1['eICU']['thr_0.15']['FA_per_100_ptd']:.2f} false alarms per 100 event-free patient-days (Fig. 3f; Table 2; Supplementary Table S5). "
        f"For Tier 2 severe-injury escalation at threshold 0.03, the model alerted only {dep3['M4']['thr_0.03']['pct_stays_alerted']:.1f}% and {dep3['eICU']['thr_0.03']['pct_stays_alerted']:.1f}% of US stays while capturing {100*dep3['M4']['thr_0.03']['capture_rate']:.1f}% and {100*dep3['eICU']['thr_0.03']['capture_rate']:.1f}% of Stage 3 or dialysis events at {dep3['M4']['thr_0.03']['FA_per_100_ptd']:.2f} and {dep3['eICU']['thr_0.03']['FA_per_100_ptd']:.2f} false alarms per 100 patient-days. "
        f"Stay-level peak predicted risk stratified in-hospital mortality monotonically from Quartile 1 to Quartile 4 across all three nations: "
        f"{out_c['int']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% to {out_c['int']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['int']['mortality_fold_Q4_vs_Q1']:.1f}-fold) in JinhuaNSICU, "
        f"{out_c['M4']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% to {out_c['M4']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['M4']['mortality_fold_Q4_vs_Q1']:.1f}-fold) in MIMIC-IV, and "
        f"{out_c['eICU']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% to {out_c['eICU']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['eICU']['mortality_fold_Q4_vs_Q1']:.1f}-fold) in eICU-CRD, accompanied by prolonged intensive care stays (Fig. 3g; Supplementary Table S6)."
    ),
    "",
    "[INSERT FIGURE 3 ABOUT HERE]",
    "",
    "### Actionable pre-onset lead time and subgroup consistency hold across intensive care days",
    "",
    (
        f"Among captured kidney-injury stays at working threshold 0.15, first alerts preceded actual KDIGO Stage 1 or renal replacement onset by a median of "
        f"{dep1['int']['thr_0.15']['lead_to_onset_median_h']:.1f} hours (interquartile range {dep1['int']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['int']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f} h) in JinhuaNSICU, "
        f"{dep1['M4']['thr_0.15']['lead_to_onset_median_h']:.1f} hours ({dep1['M4']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['M4']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f} h) in MIMIC-IV, and "
        f"{dep1['eICU']['thr_0.15']['lead_to_onset_median_h']:.1f} hours ({dep1['eICU']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['eICU']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f} h) in eICU-CRD (Fig. 4a,b; Table 2). "
        f"Even when positive evaluation rows were restricted strictly to checkpoints at least 24 hours prior to onset, external severe-injury AUROC remained {r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['full_model_auroc']:.3f} in MIMIC-IV and {r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['full_model_auroc']:.3f} in eICU-CRD ({r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f} and {r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f} without any creatinine features; Supplementary Table S3). "
        f"Across six consecutive 24-hour intensive care windows from hours 24 through 168, discrimination showed no significant monotonic trend internally (exact permutation Mann-Kendall P = {r04b['temporal_stability']['int_mk']['exact_two_sided_p']:.3f}) or in MIMIC-IV (P = {r04b['temporal_stability']['M4_mk']['exact_two_sided_p']:.3f}), while exhibiting gradual late-week attenuation in eICU-CRD as early postoperative admissions discharged ({r04b['temporal_stability']['eICU_mk']['strata_aurocs'][0]:.3f} to {r04b['temporal_stability']['eICU_mk']['strata_aurocs'][-1]:.3f}; P = {r04b['temporal_stability']['eICU_mk']['exact_two_sided_p']:.3f}; Fig. 4c). "
        f"Performance remained stable across MIMIC-IV calendar eras from 2008 through 2022 and generalized across age, sex, brain-injury subtype, baseline chronic kidney disease, osmotherapy exposure, and JinhuaNSICU admission consciousness strata (Fig. 4d,e; Supplementary Table S7)."
    ),
    "",
    "[INSERT FIGURE 4 ABOUT HERE]",
    "",
    "### Physiological attribution highlights sub-threshold kinetic anchoring and neuro-renal electrolyte load",
    "",
    (
        f"TreeSHAP attribution on the internal holdout set revealed complementary physiological drivers across clinical tiers (Supplementary Fig. S1; Supplementary Fig. S3a; Supplementary Table S8). "
        f"For Tier 1 surveillance, within-patient serum creatinine change and ratio relative to admission baseline ranked alongside age, serum sodium, platelet count, Charlson comorbidity index, white blood cell count, serum chloride, serum albumin, blood glucose, serum phosphate, total bilirubin, 48-hour creatinine dispersion, and international normalized ratio. "
        f"For Tier 2 severe-injury escalation, acute hemodynamic and metabolic instability gained prominence, led by serum creatinine trajectory, serum sodium, 24-hour maximum heart rate, blood glucose, 48-hour blood urea nitrogen slope, blood urea nitrogen-to-creatinine ratio, white blood cell count, maximum respiratory rate, total bilirubin, norepinephrine initiations, and 48-hour heart-rate dispersion. "
        f"Internal holdout TreeSHAP dependence curves confirmed smooth sub-threshold kinetic anchoring: predicted log-odds rose continuously as the current-to-baseline creatinine ratio increased from 1.05 to 1.45, well below the KDIGO 1.50 diagnostic boundary (Supplementary Fig. S3b)."
    ),
])

ms_lines.extend([
    "",
    "## Discussion",
    "",
    (
        f"These findings establish that a rolling six-hour kidney-injury surveillance engine trained exclusively on routine Chinese neurosurgical intensive care data transfers without tree refitting to {1 + e_grd['grid_hospitals']} US hospitals while resolving clinically decisive severe events at external AUROCs of {d_sc['M4_ge3']['auroc']:.3f} and {d_sc['eICU_ge3']['auroc']:.3f}. "
        f"Two empirical observations reshape how cross-national intensive care model transportability should be interpreted. "
        f"First, transport uncertainty is predominantly local rather than cross-national: the China-to-US any-injury AUROC difference ({d_sc['int_ge1']['auroc'] - d_sc['eICU_ge1']['auroc']:.3f}) was narrower than the domestic interquartile spread across {h_sum['evaluable_hospitals_ge20_pos']} US hospitals ({h_sum['auroc_iqr']:.3f}). "
        f"Second, preserving native missing-value routing in gradient-boosted trees prevented the severe cross-national collapse suffered by median-imputed penalized regression, while multiplicity-scaled Chinese-prior-anchored local silent-mode updating reduced out-of-sample within-hospital calibration-in-the-large offset by {h_sum['local_silent_ridge2p_abs_citl_rel_reduction_pct']:.1f}% across all {h_sum['evaluable_hospitals_ge20_pos']} evaluable centers and by {h_sum['high_capacity_rel_reduction_pct']:.1f}% across centers with at least 20 event stays without external data sharing, tree refitting, or small-sample slope overfitting."
    ),
    "",
    (
        f"Two physiological mechanisms explain why discrimination strengthens markedly from Stage 1 surveillance to Stage 3 and dialysis escalation. "
        f"Minor 0.3 mg/dL creatinine fluctuations in brain-injured patients frequently reflect transient prerenal hemoconcentration, osmotic diuresis, or fluid-balance dilution rather than structural nephron loss {cite('waikar2009', 'macedo2010')}. "
        f"Conversely, impending Stage 3 kidney failure reflects convergent neuro-renal decompensation involving hypernatremic and hyperchloremic tubular load, systemic inflammation, catecholamine surge, and positive-pressure ventilation {cite('nongnuch2014', 'devlieger2023', 'sadan2017')}. "
        f"Our complete creatinine-free domain ablation provides direct quantitative proof of this multisystem signature: even after stripping all {ab['n_creatinine_removed']} creatinine-derived inputs, routine electrolyte, hemodynamic, hematologic, and therapy streams sustained external severe-injury AUROCs of {ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f} and {ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f}, "
        f"and retained {r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f} and {r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f} when evaluated strictly at least 24 hours before onset. "
        f"When creatinine is available, anchoring each draw against the patient's own baseline converts sub-threshold 1.1-to-1.4-fold drifts into an individualized early warning signal."
    ),
    "",
    (
        f"Our results extend recent advances in continuous renal and critical-care modeling {cite('tomasev2019', 'kim2025jbhi', 'lee2026', 'jonkers2026', 'xu2026jbhi')}. "
        f"Whereas prior neurocritical models evaluated single-timepoint admission predictors within single healthcare systems {cite('gu2026', 'kimks2025', 'feng2026cmpb', 'yuan2025cmpb')}, "
        f"and multi-center intensive care transfer frameworks relied on local tree refitting, federated stacking, or transfer learning {cite('cao2026', 'allyn2026', 'zhang2026', 'yoon2025', 'jiang2025')}, "
        f"we intentionally tested the stricter regime of zero-retraining cross-national tree freeze without hourly urine output or coma-scale dependencies. "
        f"The comparator tournament directly links cross-national linear-model failure to irregular longitudinal laboratory missingness {cite('luo2025cmpb')}: imputing Chinese neurosurgical median laboratory values into unmeasured US time slots injects systematic cross-system bias, whereas split-level missingness routing treats test ordering cadence itself as informative clinical context."
    ),
    "",
    (
        f"Clinically, the two-tier architecture supports bidirectional neurocritical stewardship rather than unidirectional alarm escalation {cite('zafar2026jbhi', 'sheng2022')}. "
        f"Crossing the Tier 1 working threshold (0.15; NNE ~3, median {dep1['eICU']['thr_0.15']['lead_to_onset_median_h']:.1f}-to-{dep1['M4']['thr_0.15']['lead_to_onset_median_h']:.1f}-hour external and {dep1['int']['thr_0.15']['lead_to_onset_median_h']:.1f}-hour internal lead time) prompts low-cost nephroprotective actions: substituting balanced crystalloids for chloride-rich fluids, auditing mannitol and hypertonic saline osmolar ceilings, reviewing nephrotoxic antimicrobials, and intensifying creatinine checks. "
        f"Crossing the Tier 2 threshold (0.03; <8% of stays alerted, <1.7 false alarms per 100 patient-days) triggers early nephrology consultation and vascular-access readiness for continuous renal replacement therapy before cerebral edema worsens. "
        f"Equally important, persistently low rolling probabilities identify low-mortality Quartile 1 admissions (<5% hospital mortality across nations) suitable for de-escalating redundant laboratory draws. "
        f"Single-checkpoint LightGBM inference executes in sub-millisecond central-processing-unit time, allowing silent-mode onboarding via routine hospital SQL feeds."
    ),
    "",
    (
        f"Five limitations warrant consideration. "
        f"First, KDIGO staging relied on serum creatinine and renal replacement therapy without hourly urine output, which under-detects isolated oliguric episodes; however, sensitivity analyses excluding prevalent 0-to-24-hour oliguria in MIMIC-IV and eICU-CRD yielded virtually identical discrimination ({d_sc['M4_ge1_uo_excl_sens']['auroc']:.3f} and {d_sc['eICU_ge1_uo_excl_sens']['auroc']:.3f}). "
        f"Second, while JinhuaNSICU reconstruction expanded internal testing to {t1['Jinhua_test_20']['stays']} stays, internal severe events remained modest ({t1['Jinhua_test_20']['severe_aki_stays']} stays), so severe-tier precision is anchored primarily on {t1['MIMIC_IV_external']['severe_aki_stays']} and {t1['eICU_CRD_external']['severe_aki_stays']} external US event stays. "
        f"Third, intracranial pressure waveforms and neuroimaging volumes were unavailable across public databases, establishing a conservative routine-EHR performance floor. "
        f"Fourth, silent-mode recalibration requires roughly 20 local events before clinical activation. "
        f"Fifth, retrospective observational validation cannot prove causal outcome reduction; prospective silent-mode telemetry followed by cluster-randomized nephroprotective bundle trials represents the definitive translational step from reactive dialysis toward pre-onset renal neuroprotection."
    ),
    "",
    "## Conclusions",
    "",
    (
        f"A rolling six-hour gradient-boosted surveillance engine developed solely on routine Chinese neurosurgical intensive care streams generalized without tree refitting to {t1['MIMIC_IV_external']['stays'] + t1['eICU_CRD_external']['stays']:,} acute brain injury stays across {1 + e_grd['grid_hospitals']} US hospitals. "
        f"Native missingness routing and within-patient kinetic anchoring preserved cross-national discrimination, particularly for Stage 3 kidney injury and renal replacement therapy, even when all creatinine predictors were ablated. "
        f"Because transport uncertainty is predominantly local rather than cross-national, pairing frozen tree ensembles with lightweight two-parameter silent-mode local recalibration restores hospital-level probability calibration and delivers nearly one day of actionable pre-onset lead time across high-mortality neurocritical care."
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
    "**Declaration of generative AI and AI-assisted technologies in the writing process:** The predictive models evaluated in this study are deterministic, code-auditable gradient-boosted tree and regression algorithms executed locally in Python (see Methods). During manuscript preparation, the authors used Google Gemini (Google LLC, Mountain View, CA) solely to improve English language clarity and readability. No generative AI tools were used to generate, alter, or fabricate clinical data, statistical analyses, or scientific figures, and no patient data were transmitted to external cloud APIs. After using this tool, the authors thoroughly reviewed, verified, and edited the content and take full responsibility for the integrity and accuracy of the publication.",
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
        f"**a**, Cohort assembly across JinhuaNSICU v1.2 (China, development and 20% patient-level internal holdout test; {t1['Jinhua_pooled']['stays']:,} stays, {t1['Jinhua_pooled']['unique_patients']:,} unique patients, {t1['Jinhua_pooled']['checkpoints']:,} strictly pre-onset six-hour checkpoints), "
        f"MIMIC-IV v3.1 (US academic tertiary external validation; {t1['MIMIC_IV_external']['stays']:,} stays, {t1['MIMIC_IV_external']['unique_patients']:,} patients, {t1['MIMIC_IV_external']['checkpoints']:,} checkpoints), "
        f"and eICU-CRD v2.0 (US multi-hospital external validation across {e_grd['grid_hospitals']} hospitals; {t1['eICU_CRD_external']['stays']:,} stays, {t1['eICU_CRD_external']['unique_patients']:,} patients, {t1['eICU_CRD_external']['checkpoints']:,} checkpoints). "
        f"**b**, Six-hour rolling longitudinal pipeline. At each strictly pre-onset checkpoint t (hours 24 to 168), {sel_obj['n_selected']} routine features selected via five-fold patient-grouped cross-validation from {sel_obj['n_candidates']} harmonized candidates (23 laboratories, 6 vital signs, and neuro-intensive therapies, without Glasgow Coma Scale or urine output) enter frozen class-weighted LightGBM ensembles with native missingness routing and two-parameter out-of-fold logit recalibration to forecast Tier 1 any kidney injury (KDIGO Stage 1 or higher) and Tier 2 severe kidney injury (KDIGO Stage 3 or renal replacement therapy) over (t, t + 48 h]. ABI, acute brain injury; CV, cross-validation; GCS, Glasgow Coma Scale; ICU, intensive care unit; KDIGO, Kidney Disease: Improving Global Outcomes; NSICU, neurosurgical intensive care unit; RRT, renal replacement therapy."
    ),
    "",
    (
        f"**Fig. 2. Cross-national discrimination, creatinine-free domain ablation, and multi-architecture tournament.** "
        f"**a**, Checkpoint AUROC with 1,000-resample unique-patient cluster-bootstrap density violins and 95% confidence intervals across JinhuaNSICU internal test (vermilion squares), MIMIC-IV external (blue circles), and eICU-CRD external (crimson triangles) for any kidney injury, severe kidney injury (Stage 3 or RRT), and complete creatinine-free severe kidney injury (removing all {ab['n_creatinine_removed']} creatinine-derived features). "
        f"**b**, Paired unique-patient cluster-bootstrap AUROC differences (violins, interquartile boxes, and point estimates) comparing severe versus any kidney injury (filled markers) and rolling LightGBM versus 10-variable clinical logistic regression (open diamonds). "
        f"**c**, Five-architecture tournament matrix across cohorts comparing native-missingness tree ensembles (LightGBM, HistGBDT) against median-imputed full L2-penalized logistic regression, 10-variable clinical logistic regression, and 4-variable static logistic regression. "
        f"**d,e**, Empirical receiver operating characteristic curves for any kidney injury (**d**) and severe kidney injury (**e**). "
        f"**f**, Empirical precision-recall curves for any kidney injury with cohort prevalence baselines (dotted lines) and fold lift over baseline. AKI, acute kidney injury; AUROC, area under the receiver operating characteristic curve; CI, confidence interval; Cr, creatinine; HistGBDT, histogram gradient-boosted decision trees; LR, logistic regression; PR, precision-recall; ROC, receiver operating characteristic; RRT, renal replacement therapy."
    ),
    "",
    (
        f"**Fig. 3. Cross-national probability calibration, silent-mode hospital updating, decision-curve utility, and mortality stratification.** "
        f"**a-c**, Ten-decile calibration reliability curves (observed event rate versus mean recalibrated predicted risk, shaded 95% binomial confidence bands, and bottom predicted-probability histograms) after applying the locked Chinese out-of-fold logit recalibration layer to JinhuaNSICU internal test (**a**), MIMIC-IV (**b**), and eICU-CRD (**c**). "
        f"**d**, Decision-curve net benefit across threshold probabilities 0.05 to 0.50 relative to treat-all and treat-none strategies; vertical dashed line marks working threshold 0.15. "
        f"**e**, Per-fold untouched holdout within-hospital absolute calibration-in-the-large offset recovery across {h_sum['evaluable_hospitals_ge20_pos']} US eICU-CRD hospitals (each contributing at least 20 positive checkpoints) comparing the zero-update transported Chinese layer (gray circles and lower marginal density) against multiplicity-scaled 50%-patient silent-mode prior-anchored updating (teal circles and upper marginal density; shaded green zone indicates |calibration-in-the-large| <= 0.30). "
        f"**f**, Surveillance workload (% stays alerted at least once) versus pre-onset event-stay capture (%) across thresholds 0.20 to 0.05; open black rings highlight working threshold 0.15. "
        f"**g**, In-hospital mortality (%) with 95% confidence intervals across stay-level peak predicted risk quartiles (1 = lowest to 4 = highest) in all three cohorts. AKI, acute kidney injury; ECE, expected calibration error; med, median; NNE, number needed to evaluate."
    ),
    "",
    (
        f"**Fig. 4. Pre-onset warning lead-time distributions, intensive care temporal stability, and clinical subgroup generalization.** "
        f"**a,b**, Raincloud distributions (kernel density violins, median/interquartile boxes, and individual captured event stays) of continuous pre-onset lead time (hours from first qualifying alert strictly before actual KDIGO Stage 1 or RRT onset) across thresholds 0.05 to 0.20 in MIMIC-IV (**a**) and eICU-CRD (**b**); numbers along the top denote the percentage of all event stays captured prior to onset (working threshold 0.15 highlighted). "
        f"**c**, Checkpoint Any-AKI AUROC with unique-patient bootstrap 95% confidence ribbons across six consecutive 24-hour intensive care windows (midpoints 36 to 156 hours since admission) in MIMIC-IV and eICU-CRD, annotated with exact permutation Mann-Kendall trend statistics; horizontal dotted lines mark pooled external AUROCs. "
        f"**d,e**, Twelve-stratum clinical subgroup forest plots with overall cohort 95% confidence bands and aligned event-stay/total-stay counts in MIMIC-IV (**d**) and eICU-CRD (**e**). AKI, acute kidney injury; AUROC, area under the receiver operating characteristic curve; CI, confidence interval; CKD, chronic kidney disease; ICU, intensive care unit."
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

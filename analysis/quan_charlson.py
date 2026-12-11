# -*- coding: utf-8 -*-
"""quan_charlson.py: Verified Dual Quan ICD-9 + ICD-10 17-Comorbidity Charlson SQL Definitions.

Reference: Quan H, Sundararajan V, Halfon P, et al. Coding algorithms for defining comorbidities
in ICD-9-CM and ICD-10 administrative data. Med Care. 2005;43(11):1130-1139. PMID: 16224307.
Note: Acute kidney injury codes (ICD-9 584*, ICD-10 N17*) are strictly excluded from renal_disease.
"""

QUAN_DUAL_CASES = {
    "myocardial_infarct": (
        "SUBSTR(c,1,3) IN ('410','412')",
        "SUBSTR(c,1,3) IN ('I21','I22') OR SUBSTR(c,1,4) = 'I252'",
    ),
    "congestive_heart_failure": (
        "SUBSTR(c,1,3) = '428' OR SUBSTR(c,1,5) IN ('39891','40201','40211','40291','40401','40403','40411','40413','40491','40493') OR SUBSTR(c,1,4) BETWEEN '4254' AND '4259'",
        "SUBSTR(c,1,3) IN ('I43','I50') OR SUBSTR(c,1,4) IN ('I099','I110','I130','I132','I255','I420','I425','I426','I427','I428','I429','P290')",
    ),
    "peripheral_vascular_disease": (
        "SUBSTR(c,1,3) IN ('440','441') OR SUBSTR(c,1,4) IN ('0930','4373','4471','5571','5579','V434') OR SUBSTR(c,1,4) BETWEEN '4431' AND '4439'",
        "SUBSTR(c,1,3) IN ('I70','I71') OR SUBSTR(c,1,4) IN ('I731','I738','I739','I771','I790','I792','K551','K558','K559','Z958','Z959')",
    ),
    "cerebrovascular_disease": (
        "SUBSTR(c,1,3) BETWEEN '430' AND '438' OR SUBSTR(c,1,5) = '36234'",
        "SUBSTR(c,1,3) IN ('G45','G46','I60','I61','I62','I63','I64','I65','I66','I67','I68','I69') OR SUBSTR(c,1,4) = 'H340'",
    ),
    "dementia": (
        "SUBSTR(c,1,3) = '290' OR SUBSTR(c,1,4) IN ('2941','3312')",
        "SUBSTR(c,1,3) IN ('F00','F01','F02','F03','G30') OR SUBSTR(c,1,4) IN ('F051','G311')",
    ),
    "chronic_pulmonary_disease": (
        "SUBSTR(c,1,3) BETWEEN '490' AND '505' OR SUBSTR(c,1,4) IN ('4168','4169','5064','5081','5088')",
        "SUBSTR(c,1,3) IN ('J40','J41','J42','J43','J44','J45','J46','J47','J60','J61','J62','J63','J64','J65','J66','J67') OR SUBSTR(c,1,4) IN ('I278','I279','J684','J701','J703')",
    ),
    "rheumatic_disease": (
        "SUBSTR(c,1,3) = '725' OR SUBSTR(c,1,4) IN ('4465','7100','7101','7102','7103','7104','7140','7141','7142','7148')",
        "SUBSTR(c,1,3) IN ('M05','M06','M32','M33','M34') OR SUBSTR(c,1,4) IN ('M315','M351','M353','M360')",
    ),
    "peptic_ulcer_disease": (
        "SUBSTR(c,1,3) IN ('531','532','533','534')",
        "SUBSTR(c,1,3) IN ('K25','K26','K27','K28')",
    ),
    "mild_liver_disease": (
        "SUBSTR(c,1,3) IN ('570','571') OR SUBSTR(c,1,4) IN ('0706','0709','5733','5734','5738','5739','V427') OR SUBSTR(c,1,5) IN ('07022','07023','07032','07033','07044','07054')",
        "SUBSTR(c,1,3) IN ('B18','K73','K74') OR SUBSTR(c,1,4) IN ('K700','K701','K702','K703','K709','K713','K714','K715','K717','K760','K762','K763','K764','K768','K769','Z944')",
    ),
    "diabetes_without_cc": (
        "SUBSTR(c,1,4) IN ('2500','2501','2502','2503','2508','2509')",
        "SUBSTR(c,1,4) IN ('E100','E101','E106','E108','E109','E110','E111','E116','E118','E119','E120','E121','E126','E128','E129','E130','E131','E136','E138','E139','E140','E141','E146','E148','E149')",
    ),
    "diabetes_with_cc": (
        "SUBSTR(c,1,4) IN ('2504','2505','2506','2507')",
        "SUBSTR(c,1,4) IN ('E102','E103','E104','E105','E107','E112','E113','E114','E115','E117','E122','E123','E124','E125','E127','E132','E133','E134','E135','E137','E142','E143','E144','E145','E147')",
    ),
    "paraplegia": (
        "SUBSTR(c,1,3) IN ('342','343') OR SUBSTR(c,1,4) IN ('3341','3440','3441','3442','3443','3444','3445','3446','3449')",
        "SUBSTR(c,1,3) IN ('G81','G82') OR SUBSTR(c,1,4) IN ('G041','G114','G801','G802','G830','G831','G832','G833','G834','G839')",
    ),
    "renal_disease": (
        "SUBSTR(c,1,3) IN ('582','585','586','V56') OR SUBSTR(c,1,4) IN ('5880','V420','V451') OR SUBSTR(c,1,4) BETWEEN '5830' AND '5837' OR SUBSTR(c,1,5) IN ('40301','40311','40391','40402','40403','40412','40413','40492','40493')",
        "SUBSTR(c,1,3) IN ('N18','N19') OR SUBSTR(c,1,4) IN ('I120','I131','N032','N033','N034','N035','N036','N037','N052','N053','N054','N055','N056','N057','N250','Z490','Z491','Z492','Z940','Z992')",
    ),
    "malignant_cancer": (
        "SUBSTR(c,1,3) BETWEEN '140' AND '172' OR SUBSTR(c,1,4) BETWEEN '1740' AND '1958' OR SUBSTR(c,1,3) BETWEEN '200' AND '208' OR SUBSTR(c,1,4) = '2386'",
        "SUBSTR(c,1,3) IN ('C00','C01','C02','C03','C04','C05','C06','C07','C08','C09','C10','C11','C12','C13','C14','C15','C16','C17','C18','C19','C20','C21','C22','C23','C24','C25','C26','C30','C31','C32','C33','C34','C37','C38','C39','C40','C41','C43','C45','C46','C47','C48','C49','C50','C51','C52','C53','C54','C55','C56','C57','C58','C60','C61','C62','C63','C64','C65','C66','C67','C68','C69','C70','C71','C72','C73','C74','C75','C76','C81','C82','C83','C84','C85','C88','C90','C91','C92','C93','C94','C95','C96','C97')",
    ),
    "severe_liver_disease": (
        "SUBSTR(c,1,4) IN ('4560','4561','4562') OR SUBSTR(c,1,4) BETWEEN '5722' AND '5728'",
        "SUBSTR(c,1,4) IN ('I850','I859','I864','I982','K704','K711','K721','K729','K765','K766','K767')",
    ),
    "metastatic_solid_tumor": (
        "SUBSTR(c,1,3) IN ('196','197','198','199')",
        "SUBSTR(c,1,3) IN ('C77','C78','C79','C80')",
    ),
    "aids": (
        "SUBSTR(c,1,3) IN ('042','043','044')",
        "SUBSTR(c,1,3) IN ('B20','B21','B22','B24')",
    ),
}

CHARLSON_FLAGS = list(QUAN_DUAL_CASES.keys())

CHARLSON_SCORE_SQL = (
    "COALESCE(myocardial_infarct,0)+COALESCE(congestive_heart_failure,0)+COALESCE(peripheral_vascular_disease,0)"
    "+COALESCE(cerebrovascular_disease,0)+COALESCE(dementia,0)+COALESCE(chronic_pulmonary_disease,0)"
    "+COALESCE(rheumatic_disease,0)+COALESCE(peptic_ulcer_disease,0)"
    "+GREATEST(COALESCE(mild_liver_disease,0), 3*COALESCE(severe_liver_disease,0))"
    "+GREATEST(2*COALESCE(diabetes_with_cc,0), COALESCE(diabetes_without_cc,0))"
    "+GREATEST(2*COALESCE(malignant_cancer,0), 6*COALESCE(metastatic_solid_tumor,0))"
    "+2*COALESCE(paraplegia,0)+2*COALESCE(renal_disease,0)+6*COALESCE(aids,0)"
)


def build_versioned_flags_sql(ver_col="v") -> str:
    """For MIMIC-IV where icd_version (9 vs 10) is explicit on diagnoses_icd."""
    parts = []
    for k, (c9, c10) in QUAN_DUAL_CASES.items():
        parts.append(f"MAX(CASE WHEN ({ver_col} = 9 AND ({c9})) OR ({ver_col} = 10 AND ({c10})) THEN 1 ELSE 0 END) AS {k}")
    return ",\n    ".join(parts)


def build_unversioned_flags_sql() -> str:
    """For eICU diagnosis.icd9code where comma-separated tokens mix ICD-9 and ICD-10 codes without version flag."""
    parts = []
    for k, (c9, c10) in QUAN_DUAL_CASES.items():
        parts.append(
            f"MAX(CASE WHEN (NOT regexp_matches(c, '^[VE][0-9].*[A-Z]$') AND ({c9})) OR ({c10}) THEN 1 ELSE 0 END) AS {k}"
        )
    return ",\n    ".join(parts)

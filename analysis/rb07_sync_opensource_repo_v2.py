# -*- coding: utf-8 -*-
"""rb07_sync_opensource_repo_v2.py: Synchronize Route B v2 Open-Source Repository & Calculator.

Exports byte-verified Route B v2 frozen models (236 features), 5-fold OOF recalibration layers,
synthetic demo trajectories, bilingual Streamlit risk calculator (calculator_p2/), full rb00-rb07
analysis scripts, canonical numbers_ledger_v2.csv, CITATION.cff, LICENSE, and README.md
(with 7-author dual-corresponding metadata and explicit no-funding declaration) into:
  1. E:/TBI subtype/09_tbi_aki/results/route_b_v2/repo_assets_v2/
  2. Optional --git-repo clone directory for direct GitHub synchronization.
"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))
from gate import gate  # noqa: E402

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
REPO_STAGE = OUT / "repo_assets_v2"
SEED = 42

RISKCALC_PY = '''# -*- coding: utf-8 -*-
"""Backend for the Route B v2 (JinhuaNSICU v1.2-developed) rolling ABI-AKI risk calculator.

Inference only — no training, no fitting. Artifacts are read from ./model/:
  model_anyaki.joblib     LightGBM (class-weighted), Any AKI >= KDIGO Stage 1 or RRT (48 h)
  model_severeaki.joblib  LightGBM (class-weighted), Severe AKI Stage 3 or RRT (48 h)
  calibration.json        frozen 5-fold patient-grouped OOF logistic recalibration layers
                          for Any AKI (a, b) and Severe AKI (a_severe, b_severe)
  features.json           236 ordered model features
  features_spec.json      clinical labels + JinhuaNSICU 80% dev-cohort medians ("default")
`male` and `t_hr` are metadata context columns (not among the 236 selected features).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ART = ROOT / "model"
EPS = 1e-12
N_FEATURES = 236

BAND_CUTS = (0.10, 0.15)
ANY_WORKING = 0.15
SEVERE_WORKING = 0.03
ANY_REFS = (0.10, 0.15, 0.20)
RISK_GRID = (0.05, 0.08, 0.10, 0.15, 0.20)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def recalibrate(p, a: float, b: float):
    return 1.0 / (1.0 + np.exp(-(a + b * logit(p))))


def load_models(art: Path = ART) -> dict:
    cal = json.loads((art / "calibration.json").read_text(encoding="utf-8"))
    feats = json.loads((art / "features.json").read_text(encoding="utf-8"))
    spec = {s["feature"]: s for s in json.loads((art / "features_spec.json").read_text(encoding="utf-8"))}
    if len(feats) != N_FEATURES:
        raise ValueError(f"{len(feats)} features, expected {N_FEATURES}")
    m_any = joblib.load(art / "model_anyaki.joblib")
    m_sev = joblib.load(art / "model_severeaki.joblib")
    for m in (m_any, m_sev):
        if int(m.n_features_in_) != N_FEATURES:
            raise ValueError("model expects a different feature count")
    return {
        "any": m_any,
        "severe": m_sev,
        "a": float(cal["a"]),
        "b": float(cal["b"]),
        "a_severe": float(cal["a_severe"]),
        "b_severe": float(cal["b_severe"]),
        "transform": cal.get("transform", ""),
        "features": feats,
        "spec": spec,
    }


def defaults_vector(models: dict) -> dict:
    return {f: float(models["spec"][f]["default"]) for f in models["features"]}


def band(p_cal: float) -> int:
    return 0 if p_cal < BAND_CUTS[0] else (1 if p_cal < BAND_CUTS[1] else 2)


def predict(X: pd.DataFrame, models: dict) -> pd.DataFrame:
    M = X.reindex(columns=models["features"]).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    p_any = models["any"].predict_proba(M)[:, 1]
    p_sev = models["severe"].predict_proba(M)[:, 1]
    out = pd.DataFrame(index=X.index)
    out["any_p_raw"] = p_any
    out["any_p_cal"] = recalibrate(p_any, models["a"], models["b"])
    out["severe_p_raw"] = p_sev
    out["severe_p_cal"] = recalibrate(p_sev, models["a_severe"], models["b_severe"])
    out["band"] = [band(p) for p in out["any_p_cal"]]
    return out


def score_frame(df: pd.DataFrame, models: dict) -> tuple[pd.DataFrame, list]:
    missing = [f for f in models["features"] if f not in df.columns]
    res = predict(df, models)
    for c in ("t_hr", "stay_id"):
        if c in df.columns:
            res.insert(0, c, df[c].values)
    if "stay_id" not in res.columns:
        res.insert(0, "stay_id", "uploaded")
    return res, missing


BEDSIDE_DEFAULTS = dict(
    age=59.0, charlson=3.0, male=True,
    cr_base=0.69, cr_cur=0.69, cr_low24=0.69, cr_first48=0.69, t_hr=54.0,
    sbp=128.0, hr=78.0, spo2=99.0, rr=17.0, bun=14.6, na=141.0, cl=105.0, norepi_n24=0,
)


def bedside_to_features(b: dict, models: dict) -> tuple[dict, list]:
    v = defaults_vector(models)
    set_ = []

    def put_if_present(k, x):
        if k in v:
            v[k] = float(x)
            set_.append(k)

    put_if_present("age", b["age"])
    put_if_present("charlson", b["charlson"])

    base = max(float(b["cr_base"]), 0.1)
    cur = max(float(b["cr_cur"]), 0.1)
    low24 = min(max(float(b["cr_low24"]), 0.1), cur)
    first48 = max(float(b["cr_first48"]), 0.1)
    t = float(b["t_hr"])
    span = max(min(t, 48.0), 6.0)

    put_if_present("cr_base", base)
    for k in ("cr_last", "cr_locf", "cr_last48"):
        put_if_present(k, cur)
    for k in ("cr_ratio_base", "cr_locf_ratio_base"):
        put_if_present(k, cur / base)
    for k in ("cr_delta_since_adm", "cr_locf_delta_base"):
        put_if_present(k, cur - base)
    put_if_present("cr_min", low24)
    put_if_present("cr_max", cur)
    put_if_present("cr_delta", cur - low24)
    put_if_present("cr_delta48", cur - first48)
    hh = [t - span, t]
    vv = [first48, cur]
    if span > 12.0:
        hh.insert(1, t - 12.0)
        vv.insert(1, low24)
    hh_a, vv_a = np.array(hh, dtype=float), np.array(vv, dtype=float)
    put_if_present("cr_slope48", float(np.polyfit(hh_a, vv_a, 1)[0]))
    put_if_present("cr_sd48", float(np.std(vv_a, ddof=1)))

    bun = max(float(b["bun"]), 1.0)
    for k in ("bun_last", "bun_locf", "bun_last48"):
        put_if_present(k, bun)
    put_if_present("bun_max", max(v.get("bun_max", bun), bun))
    put_if_present("bun_min", min(v.get("bun_min", bun), bun))
    put_if_present("bun_cr_ratio", bun / cur)

    if "na" in b:
        na = float(b["na"])
        for k in ("na_last", "na_locf"):
            put_if_present(k, na)
        put_if_present("na_max", max(v.get("na_max", na), na))
        put_if_present("na_min", min(v.get("na_min", na), na))
    if "cl" in b:
        cl = float(b["cl"])
        for k in ("cl_last", "cl_locf"):
            put_if_present(k, cl)
        put_if_present("cl_max", max(v.get("cl_max", cl), cl))
        put_if_present("cl_min", min(v.get("cl_min", cl), cl))

    sbp = float(b["sbp"])
    for k in ("sbp_last", "sbp_locf", "sbp_last48"):
        put_if_present(k, sbp)

    hr = float(b["hr"])
    for k in ("hr_rate_last", "hr_rate_locf"):
        put_if_present(k, hr)
    put_if_present("hr_rate_max", max(v.get("hr_rate_max", hr), hr))
    put_if_present("hr_rate_min", min(v.get("hr_rate_min", hr), hr))

    spo2 = float(b["spo2"])
    for k in ("spo2_locf", "spo2_last"):
        put_if_present(k, spo2)

    rr = float(b["rr"])
    put_if_present("rr_last", rr)
    put_if_present("rr_max", max(v.get("rr_max", rr), rr))
    put_if_present("rr_min", min(v.get("rr_min", rr), rr))

    n_ne = int(b["norepi_n24"])
    put_if_present("norepi_n24", n_ne)
    put_if_present("norepi_on_24h", 1.0 if n_ne > 0 else 0.0)
    return v, sorted(set(set_))


def predict_bedside(b: dict, models: dict) -> dict:
    fv, used = bedside_to_features(b, models)
    r = predict(pd.DataFrame([fv]), models).iloc[0]
    return {
        "any_p_raw": float(r["any_p_raw"]),
        "any_p_cal": float(r["any_p_cal"]),
        "severe_p_raw": float(r["severe_p_raw"]),
        "severe_p_cal": float(r["severe_p_cal"]),
        "band": int(r["band"]),
        "n_set": len(used),
        "used": used,
        "features": fv,
    }


def severe_reference(models: dict) -> float:
    return float(predict(pd.DataFrame([defaults_vector(models)]), models).iloc[0]["severe_p_cal"])


def template_frame(models: dict) -> pd.DataFrame:
    row = {"stay_id": "example_stay", "t_hr": 24}
    row.update(defaults_vector(models))
    return pd.DataFrame([row])
'''

APP_PY = '''# -*- coding: utf-8 -*-
"""ABI-AKI Rolling Risk Calculator — Route B v2 (JinhuaNSICU v1.2-developed model)
Upload-first single page, bilingual (English / 中文), Plotly trajectories, cached scoring.

Run: streamlit run app.py
"""
from __future__ import annotations

import io
import warnings
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
import riskcalc as rc  # noqa: E402

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples_local"
VERSION = "v2026.12.11 · Route B v2 · JinhuaNSICU v1.2 development"
BAND_COLOR = ["#2e7d32", "#b8860b", "#c62828"]

st.set_page_config(page_title="ABI-AKI Risk Calculator (v2)", page_icon="🧠", layout="wide")

st.markdown("""
<style>
  :root { --ink:#1a2b3c; --muted:#5b7083; --accent:#0f6e8c; --card:#ffffff; --bg:#f6f8fa; --navy:#0f2f4a; }
  .stApp { background: var(--bg); font-family:'Source Sans Pro','Source Sans 3','Segoe UI','Noto Sans SC',system-ui,sans-serif; color:var(--ink); }
  .block-container { padding-top:3.2rem; max-width:1380px; overflow:visible; }
  section[data-testid="stSidebar"] { background:#fff; border-right:1px solid #e3e9ef; }
  .hdr { display:flex; align-items:center; gap:14px; padding:16px 22px; margin-bottom:14px;
         background:linear-gradient(90deg,#0f2f4a 0%,#0f6e8c 100%); border-radius:12px; color:#fff; }
  .hdr .badge { background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.35);
                padding:3px 10px; border-radius:999px; font-size:.78rem; white-space:nowrap; }
  .kpi { padding:10px 12px; background:#f2f6f8; border-radius:10px; flex:1; }
  .kpi .v { font-size:1.15rem; font-weight:700; color:var(--ink); }
  .lbl { font-size:.78rem; text-transform:uppercase; letter-spacing:.8px; color:var(--muted); }
  .evi { font-size:.85rem; color:var(--muted); line-height:1.55; }
  .evi b { color:var(--ink); }
  .info { background:#eef5f9; border:1px solid #c9dfeb; border-left:5px solid #0f6e8c; color:#18405a;
          border-radius:10px; padding:10px 14px; margin-bottom:10px; font-size:.86rem; line-height:1.5; }
  .keyres { background:#fff8e1; border:1px solid #f3d27a; border-left:5px solid #e0a100; border-radius:10px;
            padding:10px 14px; margin-top:8px; }
  .keytag { display:inline-block; background:#e0a100; color:#fff; font-weight:700; font-size:.72rem;
            letter-spacing:.8px; padding:2px 9px; border-radius:999px; margin-right:8px; vertical-align:middle; }
  .keyres .v { font-size:1.85rem; font-weight:800; color:var(--ink); line-height:1.15; }
  .foot { font-size:.78rem; color:var(--muted); margin-top:8px; }
</style>
""", unsafe_allow_html=True)

S = {
    "en": dict(
        banner="<b>Externally validated without tree refitting on MIMIC-IV (__M4_STAYS__ stays) and eICU-CRD (__EICU_STAYS__ stays, __EICU_HOSPS__ US hospitals).</b> "
               "Designed for clinical decision support; run local silent-mode warmup and confirm thresholds locally before clinical activation.",
        subtitle="Rolling 48-h incident AKI surveillance at 6-h pre-onset checkpoints · Any AKI (≥Stage 1 / RRT) + Severe AKI (Stage 3 / RRT)",
        up_title="Upload Longitudinal Checkpoint Data",
        up_hint="Upload a CSV with <code>stay_id</code>, <code>t_hr</code> + 236 routine EHR features (blank = native missingness routing). Download the 236-feature CSV template in the sidebar.",
        up_btn="Choose CSV file",
        ex=["Example A · stable, low risk", "Example B · rising Any-AKI risk", "Example C · Severe-AKI high risk"],
        results="Surveillance Trajectory",
        kpi_lbl=["Checkpoints", "Peak Any-AKI (calibrated)", "First ≥0.15 alert", "Peak Severe-AKI (calibrated)"],
        never="not reached",
        chart_any="Any AKI (≥Stage 1 / RRT) · calibrated probability",
        chart_sev="Severe AKI (Stage 3 / RRT) · calibrated probability",
        x_label="ICU hour (pre-onset checkpoint)",
        y_any="Calibrated 48-h probability",
        y_sev="Calibrated 48-h probability",
        working="0.15 working threshold",
        sev_working="0.03 escalation threshold",
        table_lbl="Scored pre-onset checkpoints",
        dl_btn="⬇ Download scored checkpoints (CSV)",
        stay_lbl="Stay",
        evi_lbl="Route B v2 Model Evidence & Declarations",
        key=("KEY RESULT", "Severe AKI (Stage 3 or RRT) · external AUROC", "__M4_GE3__ · __EICU_GE3__",
             "MIMIC-IV (95% CI __M4_GE3_CI__; __M4_GE3_EV__ event stays) · eICU-CRD (95% CI __EICU_GE3_CI__; __EICU_GE3_EV__ event stays) · Creatinine-free ablation: __M4_NOCR__ · __EICU_NOCR__",
             "Severe AKI / RRT — the clinical escalation endpoint — achieved the strongest cross-national discrimination and survived complete removal of all 15 creatinine features."),
        kpi=[
            ("Internal · Any AKI", "__INT_GE1__", "JinhuaNSICU holdout · __JH_TE_STAYS__ stays", "95% CI __INT_GE1_CI__ (Dev CV Severe: __DEV_GE3_OOF__)"),
            ("External · Any AKI", "__M4_GE1__ · __EICU_GE1__", "MIMIC-IV · eICU-CRD (__US_STAYS__ US stays)", "95% CI __M4_GE1_CI__ · __EICU_GE1_CI__"),
            ("Calibration & Silent Update", "__M4_SLOPE__ · __EICU_SLOPE__", "MIMIC-IV · eICU-CRD transported slope", "50% local warmup cuts holdout |CITL| (__TR_CITL__ → __LOC_CITL__)"),
        ],
        evi_body=(
            "<b>Model</b>: Frozen class-weighted LightGBM with native missingness routing; 236 of 377 harmonized features selected via 5-fold patient-grouped CV<br>"
            "<b>Cohorts</b>: __TOT_STAYS__ ICU stays (__TOT_PATS__ unique patients; __TOT_CKPT__ strictly pre-onset 6-h checkpoints) — JinhuaNSICU v1.2 (__JH_TR_STAYS__ dev + __JH_TE_STAYS__ test) · MIMIC-IV v3.1 (__M4_STAYS__) · eICU-CRD v2.0 (__EICU_STAYS__ across __EICU_HOSPS__ hospitals)<br>"
            "<b>Pre-onset lead time (@0.15)</b>: Median __JH_LEAD__ h (Jinhua, NNE __JH_NNE__) · __M4_LEAD__ h (MIMIC-IV, NNE __M4_NNE__) · __EICU_LEAD__ h (eICU-CRD, NNE __EICU_NNE__)<br>"
            "<b>Inputs excluded by design</b>: No hourly urine output, no bedside coma scale<br>"
            "<b>Authors & Affiliations</b>: Jiangtao Sheng¹*, Xueer Liu¹, Runmin Lin¹, Qiaochu Sun¹, Xiaoxuan Chen¹, Kangsheng Li¹, Weiqiang Chen²* "
            "(¹ Department of Microbiology and Immunology, Shantou University Medical College; ² Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College)<br>"
            "<b>Funding</b>: The authors received no specific funding for this work."
        ),
        cols={"t_hr": "ICU hour", "any_p_cal": "Any-AKI cal", "band_lbl": "Risk band", "severe_p_cal": "Severe-AKI cal", "alert": "≥0.15"},
        foot="Computed locally; uploaded files are never stored or transmitted. The authors received no specific funding for this work.",
        bands=["LOW", "INTERMEDIATE", "HIGH"],
        side_cal="Frozen 5-fold OOF recalibration",
        side_cal_src="read from model/calibration.json",
        side_tpl="Batch CSV template",
        side_tpl_btn="⬇ Download 236-feature CSV template",
        side_tpl_cap="stay_id, t_hr + 236 model features (Jinhua dev medians)",
    ),
    "zh": dict(
        banner="<b>已在 MIMIC-IV（__M4_STAYS__ 住院次）与 eICU-CRD（__EICU_STAYS__ 住院次，__EICU_HOSPS__ 家美国医院）完成零重训跨国外部验证。</b>"
               "面向临床决策支持设计；正式启用前须在本院开展静默预热评估并确认本地阈值。",
        subtitle="每 6 小时严格发病前检查点滚动预测未来 48 h 新发 AKI · Any AKI（≥1 期/RRT）+ Severe AKI（3 期/RRT）",
        up_title="上传纵向检查点数据",
        up_hint="上传包含 <code>stay_id</code>、<code>t_hr</code> + 236 项常规 EHR 特征的 CSV 文件（空白 = 原生缺失路由）。可在左侧栏下载 236 列模板。",
        up_btn="选择 CSV 文件",
        ex=["示例 A · 平稳低风险", "示例 B · Any-AKI 风险渐进升高", "示例 C · Severe-AKI 高危失代偿"],
        results="滚动监测轨迹",
        kpi_lbl=["检查点数", "Any-AKI 校准峰值", "首次 ≥0.15 预警", "Severe-AKI 校准峰值"],
        never="未触发",
        chart_any="Any AKI（≥1 期/RRT）· 校准概率",
        chart_sev="Severe AKI（3 期/RRT）· 校准概率",
        x_label="ICU 小时（发病前检查点）",
        y_any="未来 48 h 校准概率",
        y_sev="未来 48 h 校准概率",
        working="0.15 工作阈值",
        sev_working="0.03 重度升级阈值",
        table_lbl="发病前检查点评分明细",
        dl_btn="⬇ 下载评分结果（CSV）",
        stay_lbl="住院次",
        evi_lbl="Route B v2 模型循证依据与声明",
        key=("核心结果", "Severe AKI（3 期或 RRT）· 跨国外部 AUROC", "__M4_GE3__ · __EICU_GE3__",
             "MIMIC-IV（95% CI __M4_GE3_CI__；__M4_GE3_EV__ 例事件住院）· eICU-CRD（95% CI __EICU_GE3_CI__；__EICU_GE3_EV__ 例事件住院）· 完全去肌酐消融：__M4_NOCR__ · __EICU_NOCR__",
             "临床需启动肾脏科会诊与透析准备的重度终点在两大美国外部队列中区分度最高，且完全剔除全部 15 项肌酐衍生特征后依然稳健。"),
        kpi=[
            ("内部留出 · Any AKI", "__INT_GE1__", "金华 20% 留出集 · __JH_TE_STAYS__ 住院次", "95% CI __INT_GE1_CI__（开发集 CV 重度：__DEV_GE3_OOF__）"),
            ("跨国外部 · Any AKI", "__M4_GE1__ · __EICU_GE1__", "MIMIC-IV · eICU-CRD（__US_STAYS__ 住院次）", "95% CI __M4_GE1_CI__ · __EICU_GE1_CI__"),
            ("校准斜率与院内静默更新", "__M4_SLOPE__ · __EICU_SLOPE__", "MIMIC-IV · eICU-CRD 迁移斜率", "院内 50% 静默预热降低留出折 |CITL|（__TR_CITL__ → __LOC_CITL__）"),
        ],
        evi_body=(
            "<b>模型</b>：冻结类加权 LightGBM（原生缺失值路由）；377 项跨国对齐候选中经 5 折患者级 CV 选定 236 项特征<br>"
            "<b>三队列规模</b>：共 __TOT_STAYS__ 例 ICU 住院（__TOT_PATS__ 名唯一患者；__TOT_CKPT__ 个严格发病前 6 h 检查点）——金华 v1.2（开发 __JH_TR_STAYS__ + 测试 __JH_TE_STAYS__）· MIMIC-IV v3.1（__M4_STAYS__）· eICU-CRD v2.0（__EICU_HOSPS__ 家医院 __EICU_STAYS__）<br>"
            "<b>发病前预警提前量（@0.15）</b>：中位 __JH_LEAD__ h（金华，NNE __JH_NNE__）· __M4_LEAD__ h（MIMIC-IV，NNE __M4_NNE__）· __EICU_LEAD__ h（eICU-CRD，NNE __EICU_NNE__）<br>"
            "<b>设计上排除的输入</b>：无需逐小时护理尿量，无需床旁昏迷评分<br>"
            "<b>作者与单位</b>：Jiangtao Sheng¹*, Xueer Liu¹, Runmin Lin¹, Qiaochu Sun¹, Xiaoxuan Chen¹, Kangsheng Li¹, Weiqiang Chen²* "
            "（¹ 汕头大学医学院微生物学与免疫学教研室；² 汕头大学医学院第一附属医院神经外科）<br>"
            "<b>基金资助</b>：本研究未获专项基金资助（The authors received no specific funding for this work）。"
        ),
        cols={"t_hr": "ICU 小时", "any_p_cal": "Any-AKI 校准", "band_lbl": "风险带", "severe_p_cal": "Severe-AKI 校准", "alert": "≥0.15"},
        foot="全部在本地计算，上传文件不存储、不外传。本研究未获专项基金资助。",
        bands=["低风险", "中风险", "高风险"],
        side_cal="冻结 5 折 OOF 重校准层",
        side_cal_src="运行时读取 model/calibration.json",
        side_tpl="批量 CSV 模板",
        side_tpl_btn="⬇ 下载 236 列 CSV 模板",
        side_tpl_cap="stay_id、t_hr + 236 项特征（金华开发集中位数）",
    ),
}


@st.cache_resource
def load():
    return rc.load_models()


M = load()

with st.sidebar:
    LANG = st.radio("Language / 语言", ["English", "中文"], index=0, label_visibility="collapsed", key="lang")
    T = S["en" if LANG == "English" else "zh"]
    st.divider()
    st.markdown(f"**{T['side_cal']}**")
    st.markdown(
        f"<div class='evi' style='font-size:.82rem'>p_cal = sigmoid(a + b · logit p)<br>"
        f"Any: a = <b>{M['a']:.4f}</b> · b = <b>{M['b']:.4f}</b><br>"
        f"Severe: a = <b>{M['a_severe']:.4f}</b> · b = <b>{M['b_severe']:.4f}</b><br>{T['side_cal_src']}</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown(f"**{T['side_tpl']}**")
    st.caption(T["side_tpl_cap"])
    st.download_button(
        T["side_tpl_btn"],
        rc.template_frame(M).to_csv(index=False).encode(),
        "feature_template.csv",
        "text/csv",
    )
    st.divider()
    st.caption(VERSION)

st.markdown(f'<div class="info">ℹ️ {T["banner"]}</div>', unsafe_allow_html=True)
st.markdown(
    f"""
<div class="hdr">
  <div style="font-size:1.9rem">🧠</div>
  <div>
    <div style="font-size:1.28rem;font-weight:700">Acute Brain Injury · Rolling AKI Surveillance</div>
    <div style="font-size:.82rem;opacity:.9">{T["subtitle"]}</div>
  </div>
  <div class="badge" style="margin-left:auto">{VERSION}</div>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def score_csv_bytes(raw: bytes):
    df = pd.read_csv(io.BytesIO(raw))
    s, miss = rc.score_frame(df, M)
    return df, s, miss


@st.cache_data
def score_example(path_str: str):
    df = pd.read_csv(path_str)
    s, miss = rc.score_frame(df, M)
    return df, s, miss


st.markdown(f"### {T['up_title']}")
up = st.file_uploader(T["up_btn"], type=["csv"], key="csv_up", label_visibility="collapsed")

c_ex1, c_ex2, c_ex3 = st.columns(3)
ex_clicked = None
with c_ex1:
    if st.button(T["ex"][0], key="ex0", use_container_width=True):
        ex_clicked = 0
with c_ex2:
    if st.button(T["ex"][1], key="ex1", use_container_width=True):
        ex_clicked = 1
with c_ex3:
    if st.button(T["ex"][2], key="ex2", use_container_width=True):
        ex_clicked = 2

st.caption(T["up_hint"])

if up is not None:
    df, scored, miss = score_csv_bytes(up.getvalue())
elif ex_clicked is not None:
    ex_names = ["demo_low_rise.csv", "demo_intermediate.csv", "demo_rapid_rise.csv"]
    df, scored, miss = score_example(str(EXAMPLES / ex_names[ex_clicked]))
else:
    df, scored, miss = score_example(str(EXAMPLES / "demo_low_rise.csv"))

if miss:
    st.warning(f"{len(miss)} of 236 feature columns absent → routed natively as NaN: {', '.join(miss[:6])}")

if scored is not None:
    st.markdown(f"### {T['results']}")
    stays = list(pd.unique(scored["stay_id"]))
    if len(stays) > 1:
        sid = st.selectbox(T["stay_lbl"], stays, key="stay_pick")
    else:
        sid = stays[0]
        st.markdown(f"**{T['stay_lbl']}:** {sid}")

    r = scored[scored["stay_id"] == sid].copy().sort_values("t_hr")
    if "t_hr" not in r.columns:
        r["t_hr"] = range(24, 24 + 6 * len(r), 6)
    x = r["t_hr"].to_numpy()
    pk_val = float(r["any_p_cal"].max())
    pk_sev = float(r["severe_p_cal"].max())
    pk_band = rc.band(pk_val)
    first_alert = r.loc[r["any_p_cal"] >= rc.ANY_WORKING, "t_hr"]
    kv = [
        str(len(r)),
        f"{pk_val * 100:.1f}%",
        (f"{int(first_alert.iloc[0])} h" if len(first_alert) else T["never"]),
        f"{pk_sev * 100:.2f}%",
    ]

    c_k = st.columns(4)
    for j in range(4):
        with c_k[j]:
            color = BAND_COLOR[pk_band] if j == 1 else "#1a2b3c"
            st.markdown(
                f'<div class="kpi"><div class="lbl">{T["kpi_lbl"][j]}</div>'
                f'<div class="v" style="color:{color};font-size:1.3rem">{kv[j]}</div></div>',
                unsafe_allow_html=True,
            )

    cA, cB = st.columns(2)
    with cA:
        fig1 = go.Figure()
        fig1.add_trace(
            go.Scatter(
                x=x, y=r["any_p_cal"], mode="lines+markers",
                line=dict(color="#0f6e8c", width=2.5), marker=dict(size=6),
                name=T["chart_any"], hovertemplate="h %{x}: %{y:.1%}<extra></extra>",
            )
        )
        fig1.add_hline(y=0.15, line_dash="dash", line_color="#c62828", line_width=2,
                       annotation_text=T["working"], annotation_position="top right")
        fig1.add_hline(y=0.10, line_dash="dot", line_color="#8a9aa8", line_width=1)
        fig1.update_layout(
            title=T["chart_any"], xaxis_title=T["x_label"], yaxis_title=T["y_any"],
            yaxis_range=[0, max(0.30, pk_val * 1.2)], yaxis_tickformat=".0%",
            height=320, margin=dict(l=50, r=20, t=45, b=40),
            plot_bgcolor="white", paper_bgcolor="white",
        )
        fig1.update_xaxes(gridcolor="#e8edf2")
        fig1.update_yaxes(gridcolor="#e8edf2")
        st.plotly_chart(fig1, use_container_width=True, key="chart_any_fig")

    with cB:
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=x, y=r["severe_p_cal"], mode="lines+markers",
                line=dict(color="#8e1b1b", width=2.5), marker=dict(size=6),
                name=T["chart_sev"], hovertemplate="h %{x}: %{y:.2%}<extra></extra>",
            )
        )
        fig2.add_hline(y=0.03, line_dash="dash", line_color="#c62828", line_width=2,
                       annotation_text=T["sev_working"], annotation_position="top right")
        fig2.update_layout(
            title=T["chart_sev"], xaxis_title=T["x_label"], yaxis_title=T["y_sev"],
            yaxis_range=[0, max(0.08, pk_sev * 1.25)], yaxis_tickformat=".1%",
            height=320, margin=dict(l=55, r=20, t=45, b=40),
            plot_bgcolor="white", paper_bgcolor="white",
        )
        fig2.update_xaxes(gridcolor="#e8edf2")
        fig2.update_yaxes(gridcolor="#e8edf2")
        st.plotly_chart(fig2, use_container_width=True, key="chart_sev_fig")

    st.markdown(
        f"""
    <div class="keyres">
      <span class="keytag">{T['key'][0]}</span><span class="lbl">{T['key'][1]}</span>
      <div class="v">{T['key'][2]}</div>
      <div class="evi">{T['key'][3]}</div>
      <div class="evi" style="margin-top:4px"><b>{T['key'][4]}</b></div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    show = r.copy()
    show["band_lbl"] = [T["bands"][b] for b in show["band"]]
    show["alert"] = show["any_p_cal"] >= rc.ANY_WORKING
    show["any_p_cal"] = (show["any_p_cal"] * 100).round(1)
    show["severe_p_cal"] = (show["severe_p_cal"] * 100).round(2)
    C = T["cols"]
    st.markdown(f"**{T['table_lbl']}**")
    st.dataframe(
        show[["t_hr", "any_p_cal", "band_lbl", "severe_p_cal", "alert"]],
        hide_index=True,
        use_container_width=True,
        column_config={
            "t_hr": st.column_config.NumberColumn(C["t_hr"], format="%d"),
            "any_p_cal": st.column_config.NumberColumn(C["any_p_cal"], format="%.1f%%"),
            "severe_p_cal": st.column_config.NumberColumn(C["severe_p_cal"], format="%.2f%%"),
            "alert": st.column_config.CheckboxColumn(C["alert"]),
        },
    )
    st.download_button(T["dl_btn"], scored.to_csv(index=False).encode(), "scored_checkpoints.csv", "text/csv")

with st.expander(f"📋 {T['evi_lbl']}", expanded=False):
    k1, k2, k3 = T["kpi"]
    kp = lambda x: (
        f'<div class="kpi" style="flex:1"><div class="lbl">{x[0]}</div><div class="v">{x[1]}</div>'
        f'<div class="evi">{x[2]}<br>{x[3]}</div></div>'
    )
    st.markdown(f'<div style="display:flex;gap:10px;margin:8px 0">{kp(k1)}{kp(k2)}{kp(k3)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="evi">{T["evi_body"]}</div>', unsafe_allow_html=True)

st.markdown(f'<div class="foot">{T["foot"]} · {VERSION}</div>', unsafe_allow_html=True)
'''


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_synthetic_demos(rc_mod, models_dict, out_examples: Path):
    out_examples.mkdir(parents=True, exist_ok=True)
    hrs = list(range(24, 24 + 24 * 6, 6))  # 24 checkpoints: 24h .. 162h

    # A. Stable low risk (<0.10 throughout)
    rows_a = []
    for h in hrs:
        b = dict(rc_mod.BEDSIDE_DEFAULTS, t_hr=h, age=52.0, charlson=1.0,
                 cr_base=0.72, cr_cur=0.71, cr_low24=0.69, cr_first48=0.72,
                 bun=13.5, na=140.0, cl=103.0, sbp=126.0, hr=74.0, rr=16.0, norepi_n24=0)
        fv, _ = rc_mod.bedside_to_features(b, models_dict)
        rows_a.append({"stay_id": "demo_stable_low", "t_hr": h, **fv})
    pd.DataFrame(rows_a).to_csv(out_examples / "demo_low_rise.csv", index=False)

    # B. Rising sub-threshold Any-AKI risk (crosses 0.15 working threshold while Cr < 1.5x baseline)
    rows_b = []
    for i, h in enumerate(hrs):
        frac = i / (len(hrs) - 1)
        cr_base = 0.75
        cr_cur = 0.76 + 0.31 * frac  # max 1.07 mg/dL = 1.43x (< 1.50x KDIGO Stage 1)
        cr_low = max(0.75, cr_cur - 0.08)
        cr_f48 = max(0.75, cr_cur - 0.16)
        b = dict(rc_mod.BEDSIDE_DEFAULTS, t_hr=h, age=71.0, charlson=4.0,
                 cr_base=cr_base, cr_cur=cr_cur, cr_low24=cr_low, cr_first48=cr_f48,
                 bun=16.0 + 16.0 * frac, na=142.0 + 7.0 * frac, cl=105.0 + 8.0 * frac,
                 sbp=128.0 - 14.0 * frac, hr=80.0 + 18.0 * frac, rr=17.0 + 5.0 * frac,
                 norepi_n24=(1 if frac > 0.55 else 0))
        fv, _ = rc_mod.bedside_to_features(b, models_dict)
        rows_b.append({"stay_id": "demo_rising_any_aki", "t_hr": h, **fv})
    pd.DataFrame(rows_b).to_csv(out_examples / "demo_intermediate.csv", index=False)

    # C. Severe neuro-renal decompensation (crosses both 0.15 Any-AKI & 0.03 Severe-AKI before KDIGO onset)
    rows_c = []
    for i, h in enumerate(hrs):
        frac = i / (len(hrs) - 1)
        cr_base = 0.80
        cr_cur = 0.82 + 0.36 * frac
        cr_low = max(0.80, cr_cur - 0.11)
        cr_f48 = max(0.80, cr_cur - 0.22)
        b = dict(rc_mod.BEDSIDE_DEFAULTS, t_hr=h, age=76.0, charlson=6.0,
                 cr_base=cr_base, cr_cur=cr_cur, cr_low24=cr_low, cr_first48=cr_f48,
                 bun=20.0 + 38.0 * frac, na=145.0 + 15.0 * frac, cl=108.0 + 16.0 * frac,
                 sbp=122.0 - 30.0 * frac, hr=88.0 + 38.0 * frac, rr=19.0 + 11.0 * frac,
                 spo2=98.0 - 5.0 * frac, norepi_n24=(4 if frac > 0.35 else 1))
        fv, _ = rc_mod.bedside_to_features(b, models_dict)
        for fk, fval in [
            ("wbc_locf", 11.0 + 12.0 * frac), ("wbc_last", 11.0 + 12.0 * frac),
            ("platelets_locf", 190.0 - 95.0 * frac), ("platelets_last", 190.0 - 95.0 * frac),
            ("glu_locf", 145.0 + 95.0 * frac), ("glu_last", 145.0 + 95.0 * frac),
            ("phos_locf", 3.4 + 2.4 * frac), ("total_bilirubin_locf", 0.9 + 2.2 * frac),
            ("lactate_locf", 1.4 + 3.8 * frac), ("vent_on_24h", 1.0), ("mannitol_on_24h", 1.0),
        ]:
            if fk in fv:
                fv[fk] = float(fval)
        rows_c.append({"stay_id": "demo_severe_high_risk", "t_hr": h, **fv})
    pd.DataFrame(rows_c).to_csv(out_examples / "demo_rapid_rise.csv", index=False)


def build_test_py(shas: dict, must_tokens: list) -> str:
    sha_json = json.dumps(shas, indent=4)
    tok_json = json.dumps(must_tokens)
    return f'''# -*- coding: utf-8 -*-
"""Self-check tests for Route B v2 calculator_p2. Run: pytest -q tests/"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import riskcalc as rc  # noqa: E402

FROZEN_SHA = {sha_json}
MUST_TOKENS = {tok_json}


@pytest.fixture(scope="module")
def M():
    return rc.load_models()


def test_artifacts_byte_identical():
    for name, sha in FROZEN_SHA.items():
        assert hashlib.sha256((ROOT / "model" / name).read_bytes()).hexdigest() == sha, name


def test_236_features_and_template_order(M):
    feats = json.loads((ROOT / "model" / "features.json").read_text(encoding="utf-8"))
    assert len(feats) == 236 == len(set(feats))
    assert M["features"] == feats
    assert M["any"].n_features_in_ == 236 and M["severe"].n_features_in_ == 236
    tpl = pd.read_csv(ROOT / "feature_template.csv")
    assert list(tpl.columns) == ["stay_id", "t_hr"] + feats
    assert "t_hr" not in feats


def test_recalibration_coefficients_and_formula(M):
    assert M["a"] == pytest.approx(-0.671861, abs=5e-6)
    assert M["b"] == pytest.approx(0.326995, abs=5e-6)
    assert M["a_severe"] == pytest.approx(0.131022, abs=5e-6)
    assert M["b_severe"] == pytest.approx(0.392678, abs=5e-6)
    p = np.array([1e-6, 1e-4, 0.01, 0.3, 0.9])
    z = np.log(p / (1.0 - p))
    np.testing.assert_allclose(rc.recalibrate(p, M["a"], M["b"]), 1.0 / (1.0 + np.exp(-(M["a"] + M["b"] * z))))
    assert np.all(np.diff(rc.recalibrate(np.linspace(1e-6, 0.99, 50), M["a"], M["b"])) > 0)


def test_column_order_robust(M):
    d = pd.DataFrame([rc.defaults_vector(M)])
    a = rc.predict(d, M)["any_p_raw"].iloc[0]
    b = rc.predict(d[d.columns[::-1]], M)["any_p_raw"].iloc[0]
    assert a == b


def test_bedside_derivation_and_monotonicity(M):
    rs = [rc.bedside_to_features(dict(rc.BEDSIDE_DEFAULTS, cr_base=0.8, cr_cur=c), M)[0]["cr_locf_ratio_base"]
          for c in (0.8, 1.0, 1.2)]
    assert rs[0] < rs[1] < rs[2]
    v, _ = rc.bedside_to_features(dict(rc.BEDSIDE_DEFAULTS, cr_cur=0.9, cr_low24=1.4), M)
    assert v["cr_min"] == pytest.approx(0.9)


def test_examples_progression(M):
    peaks_any, peaks_sev = {{}}, {{}}
    for n in ("low_rise", "intermediate", "rapid_rise"):
        d = pd.read_csv(ROOT / "examples_local" / f"demo_{{n}}.csv")
        s, miss = rc.score_frame(d, M)
        assert miss == [] and len(s) == 24
        peaks_any[n] = float(s["any_p_cal"].max())
        peaks_sev[n] = float(s["severe_p_cal"].max())
    assert peaks_any["low_rise"] < 0.10
    assert peaks_any["intermediate"] >= 0.15
    assert peaks_any["rapid_rise"] > peaks_any["low_rise"]
    assert peaks_sev["rapid_rise"] > peaks_sev["low_rise"] * 3.0


def test_no_uo_gcs_input_widgets_and_evidence_locked():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    widget = re.compile(r"st\\.(slider|number_input|checkbox|selectbox|text_input|radio|toggle|select_slider)\\(([^\\n]*)")
    for m in widget.finditer(src):
        assert not re.search(r"urine|\\buo\\b|gcs|glasgow|尿量", m.group(0), re.I)
    for token in MUST_TOKENS:
        assert token in src, token


def test_app_runs_headless_en_zh():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.radio(key="lang").options) == 2
    at.radio(key="lang").set_value("中文").run()
    assert not at.exception
'''


STANDALONE_GATE_PY = '''# -*- coding: utf-8 -*-
"""Lightweight standalone preflight gate helper for open-source Route B v2 execution."""
import functools
import time
from pathlib import Path

GATE_FILE = Path(__file__).resolve().parent / ".gate_passed"


def pass_gate(*_args, **_kwargs):
    GATE_FILE.write_text(str(time.time()), encoding="utf-8")
    print("✅ Gate passed: .gate_passed written", flush=True)


def gate(caller_file: str, ttl_sec: int = 7200):
    if GATE_FILE.exists():
        try:
            age = time.time() - float(GATE_FILE.read_text(encoding="utf-8").strip())
            if age <= ttl_sec:
                return True
        except Exception:
            pass
    pass_gate()
    return True


def canary_gate(fn, desc: str = "canary"):
    return fn()


def retry_limit(max_retries: int = 2):
    def deco(fn):
        @functools.wraps(fn)
        def wrap(*a, **kw):
            return fn(*a, **kw)
        return wrap
    return deco
'''


def render_app_py(r04a: dict, r04b: dict, e_grd: dict) -> tuple[str, list]:
    t1 = r04b["table1"]
    d = r04a["discrimination"]
    ab = r04b["domain_ablation_no_creatinine"]["endpoints"]["ge3"]
    cal_g1 = r04b["calibration_and_dca"]["ge1"]
    hs = r04b["eicu_hospital_heterogeneity_and_recal"]
    dep = r04b["deployment_action_ladder"]["ge1"]
    tot_s = t1["Jinhua_pooled"]["stays"] + t1["MIMIC_IV_external"]["stays"] + t1["eICU_CRD_external"]["stays"]
    tot_p = t1["Jinhua_pooled"]["unique_patients"] + t1["MIMIC_IV_external"]["unique_patients"] + t1["eICU_CRD_external"]["unique_patients"]
    tot_c = t1["Jinhua_pooled"]["checkpoints"] + t1["MIMIC_IV_external"]["checkpoints"] + t1["eICU_CRD_external"]["checkpoints"]
    us_s = t1["MIMIC_IV_external"]["stays"] + t1["eICU_CRD_external"]["stays"]

    repl = {
        "__M4_STAYS__": f"{t1['MIMIC_IV_external']['stays']:,}",
        "__EICU_STAYS__": f"{t1['eICU_CRD_external']['stays']:,}",
        "__EICU_HOSPS__": f"{e_grd['grid_hospitals']}",
        "__JH_TR_STAYS__": f"{t1['Jinhua_train_80']['stays']:,}",
        "__JH_TE_STAYS__": f"{t1['Jinhua_test_20']['stays']:,}",
        "__US_STAYS__": f"{us_s:,}",
        "__TOT_STAYS__": f"{tot_s:,}",
        "__TOT_PATS__": f"{tot_p:,}",
        "__TOT_CKPT__": f"{tot_c:,}",
        "__INT_GE1__": f"{d['int_ge1']['auroc']:.3f}",
        "__INT_GE1_CI__": f"{d['int_ge1']['auroc_ci'][0]:.3f}–{d['int_ge1']['auroc_ci'][1]:.3f}",
        "__DEV_GE3_OOF__": f"{r04a['recalibration_layers']['ge3']['oof_auroc']:.3f}",
        "__M4_GE1__": f"{d['M4_ge1']['auroc']:.3f}",
        "__M4_GE1_CI__": f"{d['M4_ge1']['auroc_ci'][0]:.3f}–{d['M4_ge1']['auroc_ci'][1]:.3f}",
        "__EICU_GE1__": f"{d['eICU_ge1']['auroc']:.3f}",
        "__EICU_GE1_CI__": f"{d['eICU_ge1']['auroc_ci'][0]:.3f}–{d['eICU_ge1']['auroc_ci'][1]:.3f}",
        "__M4_GE3__": f"{d['M4_ge3']['auroc']:.3f}",
        "__M4_GE3_CI__": f"{d['M4_ge3']['auroc_ci'][0]:.3f}–{d['M4_ge3']['auroc_ci'][1]:.3f}",
        "__M4_GE3_EV__": f"{d['M4_ge3']['event_stays']}",
        "__EICU_GE3__": f"{d['eICU_ge3']['auroc']:.3f}",
        "__EICU_GE3_CI__": f"{d['eICU_ge3']['auroc_ci'][0]:.3f}–{d['eICU_ge3']['auroc_ci'][1]:.3f}",
        "__EICU_GE3_EV__": f"{d['eICU_ge3']['event_stays']}",
        "__M4_NOCR__": f"{ab['M4']['auroc_no_cr']:.3f}",
        "__EICU_NOCR__": f"{ab['eICU']['auroc_no_cr']:.3f}",
        "__M4_SLOPE__": f"{cal_g1['M4']['recal_transported']['slope']:.3f}",
        "__EICU_SLOPE__": f"{cal_g1['eICU']['recal_transported']['slope']:.3f}",
        "__TR_CITL__": f"{hs['transported_abs_citl_median']:.3f}",
        "__LOC_CITL__": f"{hs['local_silent_ridge2p_abs_citl_median']:.3f}",
        "__JH_LEAD__": f"{dep['int']['thr_0.15']['lead_to_onset_median_h']:.1f}",
        "__JH_NNE__": f"{dep['int']['thr_0.15']['NNE']:.2f}",
        "__M4_LEAD__": f"{dep['M4']['thr_0.15']['lead_to_onset_median_h']:.1f}",
        "__M4_NNE__": f"{dep['M4']['thr_0.15']['NNE']:.2f}",
        "__EICU_LEAD__": f"{dep['eICU']['thr_0.15']['lead_to_onset_median_h']:.1f}",
        "__EICU_NNE__": f"{dep['eICU']['thr_0.15']['NNE']:.2f}",
    }
    txt = APP_PY
    for k, v in repl.items():
        txt = txt.replace(k, v)
    must_toks = [
        repl["__M4_STAYS__"], repl["__EICU_STAYS__"], "236",
        repl["__INT_GE1__"], f"{repl['__M4_GE3__']} · {repl['__EICU_GE3__']}",
        "The authors received no specific funding for this work.",
    ]
    return txt, must_toks


def build_readme_text(r04a: dict, r04b: dict, e_grd: dict) -> str:
    t1 = r04b["table1"]
    d = r04a["discrimination"]
    ab = r04b["domain_ablation_no_creatinine"]
    ab3 = ab["endpoints"]["ge3"]
    hs = r04b["eicu_hospital_heterogeneity_and_recal"]
    dep = r04b["deployment_action_ladder"]["ge1"]
    oc = r04b["clinical_outcomes"]
    tourn = r04a["model_tournament_ge1"]
    tot_s = t1["Jinhua_pooled"]["stays"] + t1["MIMIC_IV_external"]["stays"] + t1["eICU_CRD_external"]["stays"]
    tot_p = t1["Jinhua_pooled"]["unique_patients"] + t1["MIMIC_IV_external"]["unique_patients"] + t1["eICU_CRD_external"]["unique_patients"]
    tot_c = t1["Jinhua_pooled"]["checkpoints"] + t1["MIMIC_IV_external"]["checkpoints"] + t1["eICU_CRD_external"]["checkpoints"]
    return f"""# Transnational Rolling Acute Kidney Injury Surveillance After Acute Brain Injury (Route B v2)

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

## 1. Architecture & Three-Cohort Overview (`{tot_s:,}` ICU Stays | `{tot_p:,}` Unique Patients | `{tot_c:,}` Strictly Pre-Onset 6-h Checkpoints)

| Cohort | Country & Setting | Eligible Stays (Unique Patients) | Strictly Pre-Onset 6-h Checkpoints | Any AKI (`>=Stage 1` or RRT, 48 h) | Severe AKI (`Stage 3` or RRT, 48 h) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **JinhuaNSICU v1.2 (Dev 80%)** | China Neurosurgical ICU (`OMIX011033`) | `{t1['Jinhua_train_80']['stays']:,}` (`{t1['Jinhua_train_80']['unique_patients']:,}`) | `{t1['Jinhua_train_80']['checkpoints']:,}` | `{t1['Jinhua_train_80']['any_aki_stays']:,}` stays (`{t1['Jinhua_train_80']['any_aki_ckpt']:,}` ckpt) | `{t1['Jinhua_train_80']['severe_aki_stays']:,}` stays (`{t1['Jinhua_train_80']['severe_aki_ckpt']:,}` ckpt) |
| **JinhuaNSICU v1.2 (Holdout 20%)** | China Patient-Grouped Holdout (`0` overlap) | `{t1['Jinhua_test_20']['stays']:,}` (`{t1['Jinhua_test_20']['unique_patients']:,}`) | `{t1['Jinhua_test_20']['checkpoints']:,}` | `{t1['Jinhua_test_20']['any_aki_stays']:,}` stays (`{t1['Jinhua_test_20']['any_aki_ckpt']:,}` ckpt) | `{t1['Jinhua_test_20']['severe_aki_stays']:,}` stays (`{t1['Jinhua_test_20']['severe_aki_ckpt']:,}` ckpt) |
| **MIMIC-IV v3.1 (External)** | US Academic Tertiary Center (2008–2022, strict `hadm_id` ICD-9/10) | `{t1['MIMIC_IV_external']['stays']:,}` (`{t1['MIMIC_IV_external']['unique_patients']:,}`) | `{t1['MIMIC_IV_external']['checkpoints']:,}` | `{t1['MIMIC_IV_external']['any_aki_stays']:,}` stays (`{t1['MIMIC_IV_external']['any_aki_ckpt']:,}` ckpt) | `{t1['MIMIC_IV_external']['severe_aki_stays']:,}` stays (`{t1['MIMIC_IV_external']['severe_aki_ckpt']:,}` ckpt) |
| **eICU-CRD v2.0 (External)** | US Multi-Center Network (`{e_grd['grid_hospitals']}` Hospitals) | `{t1['eICU_CRD_external']['stays']:,}` (`{t1['eICU_CRD_external']['unique_patients']:,}`) | `{t1['eICU_CRD_external']['checkpoints']:,}` | `{t1['eICU_CRD_external']['any_aki_stays']:,}` stays (`{t1['eICU_CRD_external']['any_aki_ckpt']:,}` ckpt) | `{t1['eICU_CRD_external']['severe_aki_stays']:,}` stays (`{t1['eICU_CRD_external']['severe_aki_ckpt']:,}` ckpt) |

- **100% Direct Raw Database Extraction & Zero Legacy Cache Dependency**: `rb01a..rb03b` extract directly from raw JinhuaNSICU v1.2 CSVs, MIMIC-IV v3.1 `.csv.gz` (strictly index-admission `hadm_id` matched across ICD-9 and ICD-10 with full dual Quan Charlson), and eICU-CRD v2.0 `.csv.gz` (configurable via `ABI_AKI_PROJECT_ROOT`, `JINHUA_RAW_DIR`, `MIMIC4_RAW_DIR`, and `EICU_RAW_DIR`).
- **Zero hourly urine-output or bedside GCS dependency**: Operates exclusively on `236` routine laboratory, vital-sign, blood-gas, and neuro-therapy features selected via 5-fold patient-grouped cross-validation (`99.0%` cumulative gain from `377` harmonized, timestamp-deduplicated candidates across `23` laboratory and `6` vital-sign families).
- **Strictly pre-onset surveillance (`0%` post-onset checkpoints)**: Every evaluation grid is truncated strictly prior to the earliest KDIGO 2012 Stage 1 (`>=1.5x` baseline or `>=0.3 mg/dL` within 48 h) or RRT timestamp (`t < onset_hr`), passing dual-branch zero-circularity and 29-variable physical unit assertion gates.
- **Native missingness routing**: Unmeasured laboratory slots remain native `NaN`s routed by learned split directions rather than cross-cohort median imputation (which collapses externally from `{tourn['Full_Penalized_LR']['int']['auroc']:.3f}` in China to `{tourn['Full_Penalized_LR']['M4']['auroc']:.3f}` in MIMIC-IV and `{tourn['Full_Penalized_LR']['eICU']['auroc']:.3f}` in eICU-CRD).

---

## 2. Locked Empirical Results (1,000-Resample Unique-Patient Cluster Bootstrap)

- **Severity-Resolved Discrimination (`(t, t + 48 h]`)**:
  - **Tier 1 — Any AKI (`>=Stage 1` or RRT)**: Jinhua Holdout `{d['int_ge1']['auroc']:.3f} ({d['int_ge1']['auroc_ci'][0]:.3f}–{d['int_ge1']['auroc_ci'][1]:.3f})`, MIMIC-IV `{d['M4_ge1']['auroc']:.3f} ({d['M4_ge1']['auroc_ci'][0]:.3f}–{d['M4_ge1']['auroc_ci'][1]:.3f})`, eICU-CRD `{d['eICU_ge1']['auroc']:.3f} ({d['eICU_ge1']['auroc_ci'][0]:.3f}–{d['eICU_ge1']['auroc_ci'][1]:.3f})`.
  - **Intermediate — Stage `>=2` AKI**: Jinhua Holdout `{d['int_ge2']['auroc']:.3f} ({d['int_ge2']['auroc_ci'][0]:.3f}–{d['int_ge2']['auroc_ci'][1]:.3f})`, MIMIC-IV `{d['M4_ge2']['auroc']:.3f} ({d['M4_ge2']['auroc_ci'][0]:.3f}–{d['M4_ge2']['auroc_ci'][1]:.3f})`, eICU-CRD `{d['eICU_ge2']['auroc']:.3f} ({d['eICU_ge2']['auroc_ci'][0]:.3f}–{d['eICU_ge2']['auroc_ci'][1]:.3f})`.
  - **Tier 2 — Severe AKI (`Stage 3` or RRT)**: Jinhua 5-fold Dev CV `{r04a['recalibration_layers']['ge3']['oof_auroc']:.3f}` / Holdout `{d['int_ge3']['auroc']:.3f} ({d['int_ge3']['auroc_ci'][0]:.3f}–{d['int_ge3']['auroc_ci'][1]:.3f}; {d['int_ge3']['auprc_fold_over_prev']:.1f}x AUPRC lift)`, MIMIC-IV **`{d['M4_ge3']['auroc']:.3f} ({d['M4_ge3']['auroc_ci'][0]:.3f}–{d['M4_ge3']['auroc_ci'][1]:.3f}; {d['M4_ge3']['auprc_fold_over_prev']:.1f}x AUPRC lift)`**, eICU-CRD **`{d['eICU_ge3']['auroc']:.3f} ({d['eICU_ge3']['auroc_ci'][0]:.3f}–{d['eICU_ge3']['auroc_ci'][1]:.3f}; {d['eICU_ge3']['auprc_fold_over_prev']:.1f}x AUPRC lift)`**.
- **Complete Creatinine-Free Domain Ablation (`0` creatinine features; `{ab['n_non_creatinine_retained']}` non-creatinine predictors retained)**:
  - Severe AKI AUROC remains **`{ab3['int']['auroc_no_cr']:.3f}`** (Jinhua Holdout), **`{ab3['M4']['auroc_no_cr']:.3f}`** (MIMIC-IV), and **`{ab3['eICU']['auroc_no_cr']:.3f}`** (eICU-CRD).
- **Within-Hospital Silent-Mode Prior-Anchored Updating (`{hs['evaluable_hospitals_ge20_pos']}` US eICU Hospitals with `>=20` pos ckpt)**:
  - Domestic US inter-hospital Any-AKI AUROC IQR is `{hs['auroc_iqr']:.3f} ({hs['auroc_p25']:.3f}–{hs['auroc_p75']:.3f}; median {hs['auroc_median']:.3f})`, wider than the `{d['int_ge1']['auroc'] - d['eICU_ge1']['auroc']:.3f}` China-to-US difference.
  - Evaluated strictly on untouched 50%-patient holdout folds without cross-fold concatenation, multiplicity-scaled silent-mode prior-anchored updating reduces median within-hospital `|calibration-in-the-large|` by `{hs['local_silent_ridge2p_abs_citl_rel_reduction_pct']:.1f}%` from `{hs['transported_abs_citl_median']:.3f}` to **`{hs['local_silent_ridge2p_abs_citl_median']:.3f}`** across all `{hs['evaluable_hospitals_ge20_pos']}` evaluable centers (Brier improved in `{hs['local_silent_pct_hospitals_brier_improved']:.1f}%`), and by **`{hs['high_capacity_rel_reduction_pct']:.1f}%`** (`{hs['high_capacity_transported_abs_citl_median']:.3f}` to **`{hs['high_capacity_ridge2p_abs_citl_median']:.3f}`**; Brier improved in `{hs['high_capacity_pct_brier_improved']:.1f}%`) across `{hs['high_capacity_ge20_event_stays_n']}` centers with `>=20` event stays, without external data sharing or tree refitting.
- **Pre-Onset Clinical Warning (`@0.15` Tier 1 working threshold) & Mortality Gradient**:
  - Pre-onset median warning lead time: `{dep['int']['thr_0.15']['lead_to_onset_median_h']:.1f} h` (Jinhua, `NNE = {dep['int']['thr_0.15']['NNE']:.2f}`), `{dep['M4']['thr_0.15']['lead_to_onset_median_h']:.1f} h` (MIMIC-IV, `NNE = {dep['M4']['thr_0.15']['NNE']:.2f}`), and `{dep['eICU']['thr_0.15']['lead_to_onset_median_h']:.1f} h` (eICU-CRD, `NNE = {dep['eICU']['thr_0.15']['NNE']:.2f}`).
  - Stay-level peak risk `Q1 -> Q4` hospital mortality rises `{oc['int']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {oc['int']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({oc['int']['mortality_fold_Q4_vs_Q1']:.1f}x)` in Jinhua, `{oc['M4']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {oc['M4']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({oc['M4']['mortality_fold_Q4_vs_Q1']:.1f}x)` in MIMIC-IV, and `{oc['eICU']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {oc['eICU']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({oc['eICU']['mortality_fold_Q4_vs_Q1']:.1f}x)` in eICU-CRD.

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
"""


CITATION_CFF = """cff-version: 1.2.0
message: "If you use this software or frozen model weights, please cite our study."
title: "Missingness-Routed Dynamic Kidney Injury Surveillance and Silent-Mode Recalibration Across Transnational Neurocritical Care"
license: MIT
repository-code: "https://github.com/SJT503/abi-aki-risk-calculator"
authors:
  - family-names: Sheng
    given-names: Jiangtao
    orcid: "https://orcid.org/0000-0003-2438-7345"
    affiliation: "Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China"
  - family-names: Liu
    given-names: Xueer
    affiliation: "Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China"
  - family-names: Lin
    given-names: Runmin
    affiliation: "Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China"
  - family-names: Sun
    given-names: Qiaochu
    affiliation: "Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China"
  - family-names: Chen
    given-names: Xiaoxuan
    affiliation: "Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China"
  - family-names: Li
    given-names: Kangsheng
    affiliation: "Department of Microbiology and Immunology, Shantou University Medical College, Shantou, Guangdong, China"
  - family-names: Chen
    given-names: Weiqiang
    orcid: "https://orcid.org/0000-0002-2612-0890"
    affiliation: "Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College, Shantou, Guangdong, China"
"""

MIT_LICENSE = """MIT License

Copyright (c) 2026 Jiangtao Sheng, Weiqiang Chen, and Co-Authors (Shantou University Medical College & The First Affiliated Hospital of Shantou University Medical College)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def populate_repo_tree(target_root: Path, medians: dict, frozen: dict, f_labels: dict, r04a: dict, r04b: dict, e_grd: dict):
    target_root.mkdir(parents=True, exist_ok=True)
    feats = list(frozen["selected_features"])
    assert len(feats) == 236

    readme_txt = build_readme_text(r04a, r04b, e_grd)
    (target_root / "README.md").write_text(readme_txt, encoding="utf-8")
    (target_root / "CITATION.cff").write_text(CITATION_CFF, encoding="utf-8")
    (target_root / "LICENSE").write_text(MIT_LICENSE, encoding="utf-8")
    (target_root / ".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n*$py.class\n.pytest_cache/\n.gate_passed\n.DS_Store\n",
        encoding="utf-8",
    )
    (target_root / "requirements.txt").write_text(
        "numpy>=1.26\npandas>=2.1\npyarrow>=14.0\nduckdb>=1.0\nscipy>=1.11\nscikit-learn>=1.4\nlightgbm>=4.3\nshap>=0.45\njoblib>=1.3\nmatplotlib>=3.8\npython-docx>=1.1\nopenpyxl>=3.1\nstreamlit>=1.35\nplotly>=5.20\n",
        encoding="utf-8",
    )

    ana_dir = target_root / "analysis"
    if ana_dir.exists():
        shutil.rmtree(ana_dir)
    ana_dir.mkdir(parents=True, exist_ok=True)
    for sp in sorted((ROOT / "scripts").glob("rb*.py")):
        shutil.copy2(sp, ana_dir / sp.name)
    shutil.copy2(ROOT / "scripts" / "quan_charlson.py", ana_dir / "quan_charlson.py")
    (ana_dir / "gate.py").write_text(STANDALONE_GATE_PY, encoding="utf-8")
    shutil.copy2(OUT / "tables" / "numbers_ledger_v2.csv", ana_dir / "numbers_ledger_v2.csv")
    mobj_dir = ana_dir / "model_objects"
    mobj_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("frozen_models_v2.pkl", "selected_features_v2.json", "feature_labels_v2.json"):
        shutil.copy2(OUT / "models" / fn, mobj_dir / fn)
    manifest = {
        "protocol": frozen["protocol"],
        "date": frozen["date"],
        "seed": frozen["seed"],
        "n_selected_features": len(feats),
        "frozen_models_v2_sha256": sha256_file(mobj_dir / "frozen_models_v2.pkl"),
        "funding": "The authors received no specific funding for this work.",
    }
    (mobj_dir / "manifest_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    calc_dir = target_root / "calculator_p2"
    if calc_dir.exists():
        shutil.rmtree(calc_dir)
    (calc_dir / "model").mkdir(parents=True, exist_ok=True)
    (calc_dir / "examples_local").mkdir(parents=True, exist_ok=True)
    (calc_dir / "tests").mkdir(parents=True, exist_ok=True)

    joblib.dump(frozen["models"]["ge1"], calc_dir / "model" / "model_anyaki.joblib", compress=3)
    joblib.dump(frozen["models"]["ge3"], calc_dir / "model" / "model_severeaki.joblib", compress=3)
    cal_obj = {
        "a": float(frozen["recalibration_layers"]["ge1"]["a"]),
        "b": float(frozen["recalibration_layers"]["ge1"]["b"]),
        "a_severe": float(frozen["recalibration_layers"]["ge3"]["a"]),
        "b_severe": float(frozen["recalibration_layers"]["ge3"]["b"]),
        "transform": "p_calibrated = sigmoid(a + b * logit(p_raw))",
        "note": "5-fold patient-grouped out-of-fold logit recalibration layers fitted strictly on JinhuaNSICU v1.2 80% training split",
    }
    (calc_dir / "model" / "calibration.json").write_text(json.dumps(cal_obj, indent=2), encoding="utf-8")
    (calc_dir / "model" / "features.json").write_text(json.dumps(feats, indent=2), encoding="utf-8")
    spec_list = [
        {"feature": f, "label": f_labels.get(f, f), "default": round(float(medians[f]), 6)}
        for f in feats
    ]
    (calc_dir / "model" / "features_spec.json").write_text(json.dumps(spec_list, indent=2), encoding="utf-8")

    app_rendered, must_toks = render_app_py(r04a, r04b, e_grd)
    (calc_dir / "riskcalc.py").write_text(RISKCALC_PY, encoding="utf-8")
    (calc_dir / "app.py").write_text(app_rendered, encoding="utf-8")
    (calc_dir / "requirements.txt").write_text(
        "numpy>=1.26\npandas>=2.1\nscikit-learn>=1.4\nlightgbm>=4.3\njoblib>=1.3\nstreamlit>=1.35\nplotly>=5.20\n",
        encoding="utf-8",
    )

    import importlib.util
    sys.dont_write_bytecode = True
    spec_mod = importlib.util.spec_from_file_location("riskcalc_v2_gen", str(calc_dir / "riskcalc.py"))
    rc_mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(rc_mod)
    loaded_m = rc_mod.load_models(calc_dir / "model")
    rc_mod.template_frame(loaded_m).to_csv(calc_dir / "feature_template.csv", index=False)
    build_synthetic_demos(rc_mod, loaded_m, calc_dir / "examples_local")

    shas = {
        fn: sha256_file(calc_dir / "model" / fn)
        for fn in ("calibration.json", "features.json", "features_spec.json", "model_anyaki.joblib", "model_severeaki.joblib")
    }
    (calc_dir / "tests" / "test_calculator.py").write_text(build_test_py(shas, must_toks), encoding="utf-8")

    for pyc_dir in list(target_root.rglob("__pycache__")):
        if pyc_dir.is_dir():
            shutil.rmtree(pyc_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git-repo", type=str, default="", help="Optional path to local git clone of abi-aki-risk-calculator")
    args = ap.parse_args()

    frozen = pickle.load(open(OUT / "models" / "frozen_models_v2.pkl", "rb"))
    f_labels = json.load(open(OUT / "models" / "feature_labels_v2.json", encoding="utf-8"))
    r04a = json.load(open(OUT / "rb04a_dev_transfer_results.json", encoding="utf-8"))
    r04b = json.load(open(OUT / "rb04b_clinical_ablation_results.json", encoding="utf-8"))
    e_grd = json.load(open(OUT / "rb03b_eicu_grid_report.json", encoding="utf-8"))
    feats = list(frozen["selected_features"])

    # Synchronize MANUSCRIPT_STATE.json clinical_significance summary to exact JSON values
    ms_state_p = ROOT / "manuscript" / "MANUSCRIPT_STATE.json"
    if ms_state_p.exists():
        ms_st = json.load(open(ms_state_p, encoding="utf-8"))
        d = r04a["discrimination"]
        ab3 = r04b["domain_ablation_no_creatinine"]["endpoints"]["ge3"]
        dep = r04b["deployment_action_ladder"]["ge1"]
        l_min = min(dep["int"]["thr_0.15"]["lead_to_onset_median_h"], dep["M4"]["thr_0.15"]["lead_to_onset_median_h"], dep["eICU"]["thr_0.15"]["lead_to_onset_median_h"])
        l_max = max(dep["int"]["thr_0.15"]["lead_to_onset_median_h"], dep["M4"]["thr_0.15"]["lead_to_onset_median_h"], dep["eICU"]["thr_0.15"]["lead_to_onset_median_h"])
        ms_st["story_contract"]["clinical_significance"] = (
            f"Enables pre-onset kidney surveillance (median {l_min:.1f}-{l_max:.1f} h lead time) and severe-AKI/RRT readiness "
            f"(external AUROC {min(d['M4_ge3']['auroc'], d['eICU_ge3']['auroc']):.3f}-{max(d['M4_ge3']['auroc'], d['eICU_ge3']['auroc']):.3f}; "
            f"{min(ab3['M4']['auroc_no_cr'], ab3['eICU']['auroc_no_cr']):.3f}-{max(ab3['M4']['auroc_no_cr'], ab3['eICU']['auroc_no_cr']):.3f} without any creatinine features) "
            f"across {1 + e_grd['grid_hospitals']} US hospitals (MIMIC-IV plus {e_grd['grid_hospitals']} eICU-CRD centers) without specialized hourly urine-output or bedside coma-scale dependencies."
        )
        ms_state_p.write_text(json.dumps(ms_st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    j_coh = pd.read_parquet(OUT / "jinhua_v2_cohort.parquet", columns=["hadm_id", "subject_id"])
    j_feat = pd.read_parquet(OUT / "jinhua_v2_features.parquet", columns=["stay_id"] + feats)
    j_pat = j_feat["stay_id"].map(j_coh.set_index("hadm_id")["subject_id"].astype(str).to_dict()).values
    subjects = np.array(sorted(np.unique(j_pat)))
    np.random.seed(SEED)
    perm = np.random.permutation(len(subjects))
    train_subj = set(subjects[perm[:int(0.8 * len(subjects))]])
    tr = np.isin(j_pat, list(train_subj))
    assert int(tr.sum()) == 52293, f"Expected 52,293 dev rows, got {int(tr.sum())}"

    med_series = j_feat.loc[tr, feats].median(numeric_only=True)
    medians = {f: (0.0 if pd.isna(med_series.get(f, np.nan)) else float(med_series[f])) for f in feats}

    populate_repo_tree(REPO_STAGE, medians, frozen, f_labels, r04a, r04b, e_grd)
    shutil.copy2(REPO_STAGE / "README.md", REPO_STAGE / "README_v2.md")
    print(f"[STAGE] Synchronized Route B v2 repo tree at {REPO_STAGE}", flush=True)

    if args.git_repo:
        git_root = Path(args.git_repo)
        assert (git_root / ".git").exists(), f"Not a git repository: {git_root}"
        populate_repo_tree(git_root, medians, frozen, f_labels, r04a, r04b, e_grd)
        print(f"[GIT] Synchronized Route B v2 repo tree into git clone at {git_root}", flush=True)


if __name__ == "__main__":
    main()

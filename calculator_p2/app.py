# -*- coding: utf-8 -*-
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
        banner="<b>Externally validated without tree refitting on MIMIC-IV (9,879 stays) and eICU-CRD (9,932 stays, 173 US hospitals).</b> "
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
        key=("KEY RESULT", "Severe AKI (Stage 3 or RRT) · external AUROC", "0.844 · 0.812",
             "MIMIC-IV (95% CI 0.796–0.885; 175 event stays) · eICU-CRD (95% CI 0.765–0.856; 145 event stays) · Creatinine-free ablation: 0.821 · 0.790",
             "Severe AKI / RRT — the clinical escalation endpoint — achieved the strongest cross-national discrimination and survived complete removal of all 15 creatinine features."),
        kpi=[
            ("Internal · Any AKI", "0.804", "JinhuaNSICU holdout · 879 stays", "95% CI 0.753–0.850 (Dev CV Severe: 0.929)"),
            ("External · Any AKI", "0.701 · 0.706", "MIMIC-IV · eICU-CRD (19,811 US stays)", "95% CI 0.687–0.715 · 0.687–0.723"),
            ("Calibration & Silent Update", "0.948 · 0.913", "MIMIC-IV · eICU-CRD transported slope", "50% local warmup cuts holdout |CITL| (0.441 → 0.397)"),
        ],
        evi_body=(
            "<b>Model</b>: Frozen class-weighted LightGBM with native missingness routing; 236 of 377 harmonized features selected via 5-fold patient-grouped CV<br>"
            "<b>Cohorts</b>: 24,193 ICU stays (22,182 unique patients; 269,000 strictly pre-onset 6-h checkpoints) — JinhuaNSICU v1.2 (3,503 dev + 879 test) · MIMIC-IV v3.1 (9,879) · eICU-CRD v2.0 (9,932 across 173 hospitals)<br>"
            "<b>Pre-onset lead time (@0.15)</b>: Median 16.3 h (Jinhua, NNE 3.27) · 20.6 h (MIMIC-IV, NNE 2.46) · 20.4 h (eICU-CRD, NNE 2.90)<br>"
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
        banner="<b>已在 MIMIC-IV（9,879 住院次）与 eICU-CRD（9,932 住院次，173 家美国医院）完成零重训跨国外部验证。</b>"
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
        key=("核心结果", "Severe AKI（3 期或 RRT）· 跨国外部 AUROC", "0.844 · 0.812",
             "MIMIC-IV（95% CI 0.796–0.885；175 例事件住院）· eICU-CRD（95% CI 0.765–0.856；145 例事件住院）· 完全去肌酐消融：0.821 · 0.790",
             "临床需启动肾脏科会诊与透析准备的重度终点在两大美国外部队列中区分度最高，且完全剔除全部 15 项肌酐衍生特征后依然稳健。"),
        kpi=[
            ("内部留出 · Any AKI", "0.804", "金华 20% 留出集 · 879 住院次", "95% CI 0.753–0.850（开发集 CV 重度：0.929）"),
            ("跨国外部 · Any AKI", "0.701 · 0.706", "MIMIC-IV · eICU-CRD（19,811 住院次）", "95% CI 0.687–0.715 · 0.687–0.723"),
            ("校准斜率与院内静默更新", "0.948 · 0.913", "MIMIC-IV · eICU-CRD 迁移斜率", "院内 50% 静默预热降低留出折 |CITL|（0.441 → 0.397）"),
        ],
        evi_body=(
            "<b>模型</b>：冻结类加权 LightGBM（原生缺失值路由）；377 项跨国对齐候选中经 5 折患者级 CV 选定 236 项特征<br>"
            "<b>三队列规模</b>：共 24,193 例 ICU 住院（22,182 名唯一患者；269,000 个严格发病前 6 h 检查点）——金华 v1.2（开发 3,503 + 测试 879）· MIMIC-IV v3.1（9,879）· eICU-CRD v2.0（173 家医院 9,932）<br>"
            "<b>发病前预警提前量（@0.15）</b>：中位 16.3 h（金华，NNE 3.27）· 20.6 h（MIMIC-IV，NNE 2.46）· 20.4 h（eICU-CRD，NNE 2.90）<br>"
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

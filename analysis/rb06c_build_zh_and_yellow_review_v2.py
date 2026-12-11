from gate import gate, gpu_gate, canary_gate, retry_limit  # noqa: E402,F401
# -*- coding: utf-8 -*-
"""rb06c_build_zh_and_yellow_review_v2.py: Build Gate-Verified Chinese Review Manuscripts & Yellow-Highlighted Revision Copies (IEEE JBHI Primary / CMPB Backup)."""
import json
import os
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
MS_DIR = OUT / "manuscript_v2"
CMPB_DIR = ROOT / "_submission_CMPB_v2"
JBHI_DIR = ROOT / "_submission_IEEE_JBHI_v2"

e_grd = json.load(open(OUT / "rb03b_eicu_grid_report.json", encoding="utf-8"))
r04a = json.load(open(OUT / "rb04a_dev_transfer_results.json", encoding="utf-8"))
r04b = json.load(open(OUT / "rb04b_clinical_ablation_results.json", encoding="utf-8"))
r04c = json.load(open(OUT / "rb04c_jbhi_deconfound_results.json", encoding="utf-8"))
sel_obj = json.load(open(OUT / "models" / "selected_features_v2.json", encoding="utf-8"))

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
us_stays = t1["MIMIC_IV_external"]["stays"] + t1["eICU_CRD_external"]["stays"]
us_hosps = 1 + e_grd["grid_hospitals"]

ZH_TITLE = "<hl>基于缺失值路由与院内静默重校准的急性脑损伤后肾损伤跨国动态监测</hl>"
EN_TITLE = "Missingness-Routed Dynamic Kidney Injury Surveillance and Silent-Mode Recalibration Across Transnational Neurocritical Care"

orcids = re.findall(r"0000-\d{4}-\d{4}-\d{3}[\dX]", (SCRIPT_DIR / "rb06b_build_docx_packages_v2.py").read_text(encoding="utf-8"))
ORCID_SHENG = orcids[0]
ORCID_CHEN = orcids[1]

en_md_text = (MS_DIR / "MANUSCRIPT_v2_EN.md").read_text(encoding="utf-8")
ref_block = en_md_text.split("## References\n\n", 1)[1].split("\n\n## Figure Legends", 1)[0].strip().splitlines()

ZH_TAGGED_PARAS = [
    f"# {ZH_TITLE}",
    "## 摘要",
    (
        f"急性脑损伤继发急性肾损伤显著推高神经重症死亡率，然而现有连续预测模型在不依赖人工尿量记录、昏迷评分或本地重训的条件下极难跨国泛化。"
        f"<hl>为阐明常规生理数据流如何跨越异质医疗体系迁移，本研究基于中国神经外科重症队列（JinhuaNSICU；{t1['Jinhua_pooled']['stays']:,}例住院，{t1['Jinhua_pooled']['checkpoints']:,}个发病前检查点）的{sel_obj['n_selected']}项自动化特征构建每6小时冻结梯度提升监测集成，并原封不动评估于美国MIMIC-IV（{t1['MIMIC_IV_external']['stays']:,}例住院，{t1['MIMIC_IV_external']['checkpoints']:,}个检查点）与eICU-CRD的{e_grd['grid_hospitals']}家医院（{t1['eICU_CRD_external']['stays']:,}例住院，{t1['eICU_CRD_external']['checkpoints']:,}个检查点），合计{tot_stays:,}例住院、{tot_ckpt:,}个检查点。</hl>"
        f"<hl>中位数插补及缺失指示符线性模型在跨国验证中均崩塌至{tourn['Full_Penalized_LR']['eICU']['auroc']:.3f}-{nt['Missingness_Indicator_LR']['M4']['auroc']:.3f}，而树分裂级缺失值路由保持了48小时任意肾损伤区分度（内部{d_sc['int_ge1']['auroc']:.3f}，外部{d_sc['M4_ge1']['auroc']:.3f}与{d_sc['eICU_ge1']['auroc']:.3f}），在美国多中心场景下优于掩码多层感知机与因果循环神经网络，并在3期肾损伤或透析终点上达到外部{d_sc['M4_ge3']['auroc']:.3f}与{d_sc['eICU_ge3']['auroc']:.3f}（内部{d_sc['int_ge3']['auroc']:.3f}，开发集交叉验证{r04a['recalibration_layers']['ge3']['oof_auroc']:.3f}）。</hl>"
        f"<hl>完全剔除全部{ab['n_creatinine_removed']}项肌酐特征后，重度肾损伤区分度在内部仍达{ab['endpoints']['ge3']['int']['auroc_no_cr']:.3f}、外部达{ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f}与{ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f}；工作阈值0.15在单调死亡率梯度下提供外部中位{min(dep1['eICU']['thr_0.15']['lead_to_onset_median_h'], dep1['M4']['thr_0.15']['lead_to_onset_median_h']):.1f}至{max(dep1['eICU']['thr_0.15']['lead_to_onset_median_h'], dep1['M4']['thr_0.15']['lead_to_onset_median_h']):.1f}小时发病前预警。</hl>"
        f"<hl>美国国内{h_sum['evaluable_hospitals_ge20_pos']}家医院间区分度四分位间距（{h_sum['auroc_iqr']:.3f}）大于中美跨国差值，中国先验锚定院内静默更新将留出折中位总体校准偏移由{h_sum['transported_abs_citl_median']:.3f}降至{h_sum['local_silent_ridge2p_abs_citl_median']:.3f}，并在{h_sum['high_capacity_ge20_event_stays_n']}家满20例事件中心降低{h_sum['high_capacity_rel_reduction_pct']:.1f}%（{h_sum['high_capacity_transported_abs_citl_median']:.3f}至{h_sum['high_capacity_ridge2p_abs_citl_median']:.3f}）。</hl>"
        f"<hl>由此，将冻结缺失值路由树集成与容量门控院内静默重校准相结合，为跨国神经重症早期肾脏保护确立了零重训部署新框架。</hl>"
    ),
    "**关键词：** 急性脑损伤；急性肾损伤；动态风险监测；<hl>信息性缺失值路由；院内静默重校准</hl>；跨国外部验证",
    "## 引言",
    (
        "急性肾损伤并发于10%至25%的创伤性脑损伤、动脉瘤性蛛网膜下腔出血、脑出血及重度缺血性卒中神经重症住院患者，使院内死亡风险升高三至六倍 [1-5]。"
        "由于脑-肾轴交互耦合了交感儿茶酚胺风暴与强化颅内压管理，神经重症病房面临着有别于普通内科或外科重症的独特肾脏风险环境 [6-8]。"
        "具体而言，临床救治常规联用甘露醇与高渗盐水冲击脱水、高氯晶体液复苏及升压药灌注支持，在血清肌酐跨越改善全球肾脏病预后组织（KDIGO）诊断阈值前便已对肾小管施加急性高钠与高渗负荷 [9,10]。"
        "一旦出现诊断性肌酐升高，实质性肾小管损伤往往已经形成，留给减停高渗药物或准备肾脏替代治疗的干预窗口极为有限。"
    ),
    (
        "已发表的脑损伤后急性肾损伤机器学习模型大多基于单一医疗体系内的首日入院静态快照 [11-13]，<hl>这与近期仅在国内医院网络内部验证的神经重症预后模型相似 [14,15]</hl>。"
        "由于静态快照将生理状态冻结在入科首日，难以捕捉重症监护第2至第7天持续演变的继发性肾脏打击。"
        "连续滚动预测引擎虽已推动综合重症急性肾损伤动态监测 [16-19]，但向全球神经重症病房推广仍面临双重临床与信息学瓶颈。"
        "一方面，多数连续监测架构高度依赖逐小时导尿管尿量流与人工格拉斯哥昏迷评分（GCS），而此类指标在各国病房数字化程度不一且易受高渗利尿干扰。"
        "<hl>另一方面，常规实验室化验虽已普遍自动化，但不同国家间悬殊的采血频次差异会导致传统插补线性模型与未校准概率输出在跨院迁移时严重失准 [20-23]。</hl>"
    ),
    (
        f"<hl>本研究构建并检验一种零重训跨国动态监测架构：仅基于中国神经外科重症常规数据流训练带分裂级缺失值路由的每6小时梯度提升决策树，并将锁定树权重原封不动迁移至美国{us_hosps}家医院。</hl>"
        "<hl>为解耦缺失值表征与非线性交互能力的作用，我们在同一开发集上系统对比了原生缺失路由树集成、中位数插补线性回归、显式缺失指示符线性回归、掩码多层感知机及因果掩码门控循环单元（Causal Mask-GRU）。</hl>"
        "<hl>为在不共享患者数据、不重训决策树的前提下纠正各医院基线风险偏移，我们进一步建立了锚定中国开发集先验的容量门控院内静默逻辑重校准机制。</hl>"
        "<hl>结合中美两国三队列完全无肌酐全域消融、非慢性肾脏病分层、高渗毫渗量剂量反应及院内死亡率追踪，本研究系统评估常规生理流能否支撑跨洲际的发病前早期肾脏保护。</hl>"
    ),
    "## 方法",
    "### 研究设计与三队列构建",
    (
        "本项回顾性三队列预后验证研究严格遵循TRIPOD+AI报告指南与PROBAST+AI方法学标准 [24,25]。"
        "模型开发与内部独立留出评估基于中国专科神经外科重症公开数据库JinhuaNSICU v1.2（国家基因组科学数据中心编号OMIX011033）[26]。"
        "零重训跨国外部验证在美国两大独立数据库中实施：贝斯以色列女执事医疗中心单中心三甲数据库MIMIC-IV v3.1（2008至2022年）[27] 与覆盖全美的多中心远程重症数据库eICU-CRD v2.0（2014至2015年）[28]。"
        "<hl>三库统一按当次住院纳入年龄满18岁、主要诊断为急性脑损伤（创伤性脑损伤、脑出血、蛛网膜下腔出血、缺血性或未特指卒中、缺氧缺血性脑病或急性脑炎）且重症监护时长满24小时的成人病例。</hl>"
        "<hl>在JinhuaNSICU中，通过合并间隔不超过120分钟的连续神经外科重症治疗医嘱并结合转科时间戳重构完整重症住院周期；基线合并症统一采用ICD-9与ICD-10双编码Quan Charlson算法评定 [29]。</hl>"
    ),
    "### 地标定义与滚动纵向终点",
    (
        "为区分重症监护期间新发肾功能恶化与入院既发社区获得性肾衰竭，滚动监测统一自入科后24小时地标启动。"
        "基线血清肌酐严格依据入科24小时内记录界定，取0至24小时最低肌酐（若无采血则取入科前24小时内急诊肌酐）。"
        "凡在24小时或之前已达KDIGO 1期血清肌酐标准（较基线升高至少1.5倍或急性升高至少0.3 mg/dL）或已启动肾脏替代治疗的住院均予排除 [10]。"
        "<hl>住院满30小时的达标病例自第24至第168小时每6小时评估一次，统一在出科前6小时及首次KDIGO 1期或透析发生前严格截断，确保训练与验证集中发病后检查点为零。</hl>"
        "在每个发病前检查点t，第一层级（任意肾损伤）终点为(t, t + 48.0 h]内新发KDIGO 1期及以上或透析；第二层级（重度肾损伤）终点为同窗口内新发KDIGO 3期肌酐标准或透析。"
    ),
    "### 特征工程与原生缺失值路由",
    (
        "为构建无人工护理依赖的常规监测底线，模型输入排除了尿量与GCS评分。"
        "<hl>我们对齐并去重13项生化肾功（肌酐、尿素氮、钠、钾、氯、碳酸氢根、阴离子间隙、血糖、镁、磷、乳酸、白蛋白、总胆红素）、10项血常规凝血血气（血红蛋白、比容、红细胞分布宽度、白细胞、血小板、国际标准化比值、pH、氧分压、二氧化碳分压、碱剩余）及6项生命体征（心率、收缩压、平均动脉压、呼吸、血氧、体温），全部29类变量通过物理单位核验。</hl>"
        "在检查点t，严格因果回看提取24小时统计量（最近值、极值、变化、斜率、频次、离散度、距今时长）、48小时趋势、结转值及24小时通气、升压、镇静、利尿、甘露醇与高渗盐水暴露。"
        "<hl>未采血时段保留原生缺失值交由树节点路由，不做跨库中位数插补。</hl>"
    ),
]

ZH_TAGGED_PARAS.extend([
    "### 患者级分组特征筛选与模型架构",
    (
        "<hl>JinhuaNSICU按唯一患者标识确定性划分为80%开发集与20%内部独立留出测试集，确保两组患者零重叠。</hl>"
        "全部特征筛选、决策树拟合、对比基线训练及先验重校准均严格限制在80%开发集内部完成。"
        f"<hl>剔除开发集完全未采集的6项候选列后，{sel_obj['n_candidates']}项对齐特征进入五折患者分组交叉验证，采用类别逆频率加权LightGBM梯度提升树（800棵树，学习率0.02，最大叶节点127）[30]，按五折平均归一化分裂增益保留累积增益达99.0%的前{sel_obj['n_selected']}项特征。</hl>"
        "在开发集上分别针对任意肾损伤、2期及以上肾损伤和重度肾损伤拟合冻结LightGBM集成，随后原封不动迁移至JinhuaNSICU留出集、MIMIC-IV与eICU-CRD。"
    ),
    "### 折外重校准与容量门控院内静默更新",
    (
        "由于逆频率类别加权会使原始树概率偏离自然临床患病率，我们在JinhuaNSICU开发集内部基于五折患者分组折外预测拟合双参数逻辑重校准层。"
        "将该锁定的中国校准层直接迁移至MIMIC-IV与eICU-CRD，可在零重训条件下评估校准斜率、总体校准偏移（CITL）、预期校准误差（ECE）、Brier评分及决策曲线净获益 [31,32]。"
        "<hl>为模拟单家医院在不共享病例数据、不重训决策树条件下的静默接入，我们在eICU-CRD中纳入至少贡献20个阳性与20个阴性检查点的医院，采用患者互斥两折50%本地预热并在各自未触碰留出半院上独立评估（零跨折拼接）。</hl>"
        f"<hl>具体而言，对拥有N_h个预热检查点的医院h，最小化中国先验锚定惩罚逻辑目标函数 min_{{Δa, Δb}} Σ_{{k=1..N_h}} [log(1 + exp(η_k)) − y_k η_k] + (λ_a / 2)(Δa)² + (λ_b / 2)(Δb)²，其中η_k = z_k + Δa + Δb (z_k − z̄_h)，z_k = a_CN + b_CN logit(p_raw,k) 为锁定的中国开发集折外对数优势得分（a_CN = {c1_a:.3f}，b_CN = {c1_b:.3f}；λ_a = 30，λ_b = 100）。</hl>"
        "<hl>为防止建院初期小样本过拟合，我们将该估计器与容量门控规则配对：在本地累积满20例事件住院（或100例预热入院）前保持冻结中国校准层不变。</hl>"
        "临床监测负荷通过发病前事件住院捕获率、需评估人数（NNE）、每100无事件患者日误报次数及连续超前预警时间定量表征。"
    ),
    "### 多架构竞赛、消融验证与统计分析",
    (
        "<hl>全部置信区间与配对模型比较均采用按唯一患者标识聚类的整群自助抽样，以校正同一患者纵向多检查点与重复入科的相关性。</hl>"
        f"<hl>为在同一{sel_obj['n_selected']}特征空间与80%开发集上严格区分缺失值表征与非线性容量，八模型竞赛将LightGBM和直方图梯度提升树（HistGBDT）同中位数插补L2正则逻辑回归、显式缺失指示符L2正则逻辑回归（拼接标准化插补值与{sel_obj['n_selected']}项二值缺失掩码）、双隐藏层掩码多层感知机（Mask-MLP）、在开发集内部患者分组验证折早停的因果单向掩码门控循环单元（Causal Mask-GRU）以及10变量动态与4变量静态临床回归进行正交对比。</hl>"
        f"<hl>为排除诊断循环性与基线肾病差异的干扰，我们实施了完全无肌酐全域消融（剔除全部{ab['n_creatinine_removed']}项肌酐特征，仅用{ab['n_non_creatinine_retained']}项非肌酐特征重训）、严格提前至少24小时检查点评估及按既往慢性肾脏病分层的重度终点检验。</hl>"
        "补充敏感性分析涵盖24、54与72小时预测窗口、纯肌酐3期标准、排除入科0至24小时少尿病例、24小时无慢性肾脏病地标高渗毫渗量剂量分层及峰值风险四分位院内死亡率分析。"
        "时间稳定性与生理归因分别通过连续6个24小时窗口的精确置换Mann-Kendall趋势检验 [33]、MIMIC-IV年代分层、12层临床亚组及留出集TreeSHAP归因评估 [34]。"
    ),
    "## 结果",
    "### 三队列构建揭示中美神经重症救治暴露存在显著跨国分布差异",
    (
        f"<hl>中美三库共纳入{tot_stays:,}例成人脑损伤重症住院（{tot_pats:,}名患者），贡献{tot_ckpt:,}个发病前6小时检查点</hl>（图 1a,b；表 1；补充表 S1）。"
        f"<hl>JinhuaNSICU共{t1['Jinhua_pooled']['stays']:,}例住院（{t1['Jinhua_pooled']['unique_patients']:,}名患者；{t1['Jinhua_pooled']['checkpoints']:,}个检查点），分为{t1['Jinhua_train_80']['stays']:,}例开发集（{t1['Jinhua_train_80']['any_aki_stays']}例任意与{t1['Jinhua_train_80']['severe_aki_stays']}例重度损伤）和{t1['Jinhua_test_20']['stays']:,}例留出集（{t1['Jinhua_test_20']['any_aki_stays']}例任意与{t1['Jinhua_test_20']['severe_aki_stays']}例重度损伤）。</hl>"
        f"<hl>外部验证涵盖MIMIC-IV的{t1['MIMIC_IV_external']['stays']:,}例住院（{t1['MIMIC_IV_external']['checkpoints']:,}个检查点；{t1['MIMIC_IV_external']['any_aki_stays']:,}例任意与{t1['MIMIC_IV_external']['severe_aki_stays']}例重度损伤）及eICU-CRD跨{e_grd['grid_hospitals']}院的{t1['eICU_CRD_external']['stays']:,}例住院（{t1['eICU_CRD_external']['checkpoints']:,}个检查点；{t1['eICU_CRD_external']['any_aki_stays']:,}例任意与{t1['eICU_CRD_external']['severe_aki_stays']}例重度损伤）。</hl>"
        f"美国患者年龄更大且基线慢性肾脏病更高（金华{t1['Jinhua_pooled']['ckd_pct']:.1f}%，美国为{t1['MIMIC_IV_external']['ckd_pct']:.1f}%与{t1['eICU_CRD_external']['ckd_pct']:.1f}%），而中国患者更年轻（中位{t1['Jinhua_pooled']['age_med_iqr'][0]:.0f}岁，美国{t1['MIMIC_IV_external']['age_med_iqr'][0]:.0f}岁），高渗治疗（{t1['Jinhua_pooled']['osmo_exposed_pct']:.1f}%，高于美国的{t1['MIMIC_IV_external']['osmo_exposed_pct']:.1f}%与{t1['eICU_CRD_external']['osmo_exposed_pct']:.1f}%）和有创通气（{t1['Jinhua_pooled']['vent_exposed_pct']:.1f}%，高于美国的{t1['MIMIC_IV_external']['vent_exposed_pct']:.1f}%与{t1['eICU_CRD_external']['vent_exposed_pct']:.1f}%）更高。"
    ),
    "[INSERT FIGURE 1 ABOUT HERE]",
    "[INSERT TABLE 1 ABOUT HERE]",
    "### 外部区分效能随肾损伤严重度单调跃升且全面优于线性与神经循环基线",
    (
        "<hl>在零重训跨国迁移下，美国两大外部队列的区分效能随肾损伤严重度升高单调增强，三队列精确率-召回率曲线下面积（AUPRC）较基线患病率的提升倍数亦大幅跃升</hl>（图 2a,d-f；表 2）。"
        f"针对48小时任意肾损伤，检查点AUROC在JinhuaNSICU留出集为<hl>{d_sc['int_ge1']['auroc']:.3f}（95%置信区间{d_sc['int_ge1']['auroc_ci'][0]:.3f}-{d_sc['int_ge1']['auroc_ci'][1]:.3f}），在MIMIC-IV为{d_sc['M4_ge1']['auroc']:.3f}（{d_sc['M4_ge1']['auroc_ci'][0]:.3f}-{d_sc['M4_ge1']['auroc_ci'][1]:.3f}），在eICU-CRD为{d_sc['eICU_ge1']['auroc']:.3f}（{d_sc['eICU_ge1']['auroc_ci'][0]:.3f}-{d_sc['eICU_ge1']['auroc_ci'][1]:.3f}），AUPRC分别达基线患病率的{d_sc['int_ge1']['auprc_fold_over_prev']:.1f}倍、{d_sc['M4_ge1']['auprc_fold_over_prev']:.1f}倍与{d_sc['eICU_ge1']['auprc_fold_over_prev']:.1f}倍</hl>。"
        f"<hl>针对2期及以上肾损伤，三队列AUROC升至{d_sc['int_ge2']['auroc']:.3f}、{d_sc['M4_ge2']['auroc']:.3f}与{d_sc['eICU_ge2']['auroc']:.3f}；针对3期肾损伤或透析，外部AUROC进一步升至MIMIC-IV的{d_sc['M4_ge3']['auroc']:.3f}（{d_sc['M4_ge3']['auroc_ci'][0]:.3f}-{d_sc['M4_ge3']['auroc_ci'][1]:.3f}；AUPRC提升{d_sc['M4_ge3']['auprc_fold_over_prev']:.1f}倍）与eICU-CRD的{d_sc['eICU_ge3']['auroc']:.3f}（{d_sc['eICU_ge3']['auroc_ci'][0]:.3f}-{d_sc['eICU_ge3']['auroc_ci'][1]:.3f}；提升{d_sc['eICU_ge3']['auprc_fold_over_prev']:.1f}倍；配对重度减任意增益+{pair['M4_ge3_minus_ge1']['delta_point']:.3f}与+{pair['eICU_ge3_minus_ge1']['delta_point']:.3f}，均P < 0.002；图 2b）。</hl>"
        f"<hl>在JinhuaNSICU留出集中，重度肾损伤AUROC为{d_sc['int_ge3']['auroc']:.3f}（{d_sc['int_ge3']['auroc_ci'][0]:.3f}-{d_sc['int_ge3']['auroc_ci'][1]:.3f}；{d_sc['int_ge3']['event_stays']}例事件住院AUPRC提升{d_sc['int_ge3']['auprc_fold_over_prev']:.1f}倍；开发集五折交叉验证AUROC为{r04a['recalibration_layers']['ge3']['oof_auroc']:.3f}）。</hl>"
        "上述趋势在24、54与72小时窗口、纯肌酐3期标准及排除0至24小时既发少尿的外部敏感性分析中保持一致（补充表 S2）。"
    ),
    (
        "<hl>八架构公平竞赛揭示了分裂级缺失值路由在跨国采样稀疏度偏移下优于插补线性模型与掩码神经网络的核心机制（图 2c；补充表 S3）。</hl>"
        f"<hl>基于全部{sel_obj['n_selected']}项特征的中位数插补L2正则逻辑回归虽在中国内部接近LightGBM（{tourn['Full_Penalized_LR']['int']['auroc']:.3f}与{d_sc['int_ge1']['auroc']:.3f}），但跨国迁移至美国时崩塌至MIMIC-IV的{tourn['Full_Penalized_LR']['M4']['auroc']:.3f}与eICU-CRD的{tourn['Full_Penalized_LR']['eICU']['auroc']:.3f}，劣于4变量静态基线（{tourn['Static4_LR']['M4']['auroc']:.3f}与{tourn['Static4_LR']['eICU']['auroc']:.3f}）。</hl>"
        f"<hl>即便向线性逻辑回归显式拼接{sel_obj['n_selected']}项二值缺失指示符，外部区分度依然停滞在{nt['Missingness_Indicator_LR']['M4']['auroc']:.3f}与{nt['Missingness_Indicator_LR']['eICU']['auroc']:.3f}（内部{nt['Missingness_Indicator_LR']['int']['auroc']:.3f}），证实加性缺失偏置项无法抵消跨国插补值偏差。</hl>"
        f"<hl>相反，非线性掩码门控恢复了神经网络跨国泛化（Mask-MLP外部{nt['Mask_MLP_Neural']['M4']['auroc']:.3f}与{nt['Mask_MLP_Neural']['eICU']['auroc']:.3f}；Causal Mask-GRU内部{nt['Mask_GRU_Sequential']['int']['auroc']:.3f}，外部{nt['Mask_GRU_Sequential']['M4']['auroc']:.3f}与{nt['Mask_GRU_Sequential']['eICU']['auroc']:.3f}），但冻结LightGBM仍取得最高多中心外部区分度（{d_sc['M4_ge1']['auroc']:.3f}与{d_sc['eICU_ge1']['auroc']:.3f}；跨{e_grd['grid_hospitals']}家美国医院较Causal Mask-GRU提升+{pair_c['Mask_GRU_Sequential']['eICU']['delta_point']:.3f}，P < 0.002；较10变量临床回归提升+{pair['M4_lgbm_minus_enriched10']['delta_point']:.3f}与+{pair['eICU_lgbm_minus_enriched10']['delta_point']:.3f}，均P < 0.002），HistGBDT亦表现稳健（{tourn['HistGBDT']['M4']['auroc']:.3f}与{tourn['HistGBDT']['eICU']['auroc']:.3f}）。</hl>"
        f"<hl>仅在无既往慢性肾脏病患者中评估重度终点仍保持高倍富集（内部AUROC {ckd_s3['int']['No_CKD']['auroc']:.3f}；MIMIC-IV {ckd_s3['M4']['No_CKD']['auroc']:.3f}，AUPRC提升{ckd_s3['M4']['No_CKD']['auprc_fold_over_prev']:.1f}倍；eICU-CRD {ckd_s3['eICU']['No_CKD']['auroc']:.3f}，提升{ckd_s3['eICU']['No_CKD']['auprc_fold_over_prev']:.1f}倍），而完全剥离全部{ab['n_creatinine_removed']}项肌酐特征后重度肾损伤AUROC在三队列仍达{ab['endpoints']['ge3']['int']['auroc_no_cr']:.3f}、{ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f}（{ab['endpoints']['ge3']['M4']['auroc_ci_no_cr'][0]:.3f}-{ab['endpoints']['ge3']['M4']['auroc_ci_no_cr'][1]:.3f}）与{ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f}（{ab['endpoints']['ge3']['eICU']['auroc_ci_no_cr'][0]:.3f}-{ab['endpoints']['ge3']['eICU']['auroc_ci_no_cr'][1]:.3f}；补充图 S1；补充表 S3）。</hl>"
    ),
    "[INSERT FIGURE 2 ABOUT HERE]",
    "[INSERT TABLE 2 ABOUT HERE]",
    "### 美国院间异质性超过跨国差异且响应容量门控院内静默更新",
    (
        f"<hl>中国开发集折外重校准层在不触碰美国标签下将三队列任意肾损伤斜率分别校正至{cal['ge1']['int']['recal_transported']['slope']:.2f}（ECE {cal['ge1']['int']['recal_transported']['ece']:.3f}）、{cal['ge1']['M4']['recal_transported']['slope']:.2f}（ECE {cal['ge1']['M4']['recal_transported']['ece']:.3f}）与{cal['ge1']['eICU']['recal_transported']['slope']:.2f}（ECE {cal['ge1']['eICU']['recal_transported']['ece']:.3f}），在0.05至0.35阈值内均获正向净获益（图 3a-d；补充表 S4）。</hl>"
        f"<hl>在{h_sum['evaluable_hospitals_ge20_pos']}家eICU-CRD医院中，院内AUROC中位数为{h_sum['auroc_median']:.3f}，四分位间距达{h_sum['auroc_iqr']:.3f}，大于中美跨国差值（{d_sc['int_ge1']['auroc'] - d_sc['eICU_ge1']['auroc']:.3f}；补充图 S2）。</hl>"
        f"<hl>在未触碰50%留出折上，中国先验锚定更新使{h_sum['evaluable_hospitals_ge20_pos']}院中位|CITL|由{h_sum['transported_abs_citl_median']:.3f}降至{h_sum['local_silent_ridge2p_abs_citl_median']:.3f}（下降{h_sum['local_silent_ridge2p_abs_citl_rel_reduction_pct']:.1f}%）。</hl>"
        f"<hl>鉴于事件不足20例（{h_cap['underpowered_lt20_event_stays']['n_hospitals']}院）或50例预热时受小样本方差制约，容量门控机制至关重要：在满20例事件的{h_sum['high_capacity_ge20_event_stays_n']}家中心，中位偏移下降{h_sum['high_capacity_rel_reduction_pct']:.1f}%（{h_sum['high_capacity_transported_abs_citl_median']:.3f}至{h_sum['high_capacity_ridge2p_abs_citl_median']:.3f}；100例预热降至{h_sum['warmup_volume_ladder']['N_100_patients']['local_silent_ridge2p_abs_citl_median']:.3f}），门控策略在{h_cap['capacity_gated_policy_all57']['pct_non_degraded_or_improved_citl']:.1f}%医院维持或改善了偏移且斜率更稳健（图 3e；补充表 S4）。</hl>"
    ),
    "### 发病前滚动监测以紧凑告警负荷捕获高死亡率肾损伤并验证高渗剂量梯度",
    (
        f"在第一层级预设工作阈值0.15下，滚动监测在JinhuaNSICU、MIMIC-IV与eICU-CRD中分别预警{dep1['int']['thr_0.15']['pct_stays_alerted']:.1f}%、{dep1['M4']['thr_0.15']['pct_stays_alerted']:.1f}%与{dep1['eICU']['thr_0.15']['pct_stays_alerted']:.1f}%的住院，"
        f"<hl>在发病前捕获{100*dep1['int']['thr_0.15']['capture_rate']:.1f}%（{dep1['int']['thr_0.15']['n_captured_stays']}/{dep1['int']['thr_0.15']['n_event_stays']}）、{100*dep1['M4']['thr_0.15']['capture_rate']:.1f}%（{dep1['M4']['thr_0.15']['n_captured_stays']:,}/{dep1['M4']['thr_0.15']['n_event_stays']:,}）与{100*dep1['eICU']['thr_0.15']['capture_rate']:.1f}%（{dep1['eICU']['thr_0.15']['n_captured_stays']}/{dep1['eICU']['thr_0.15']['n_event_stays']:,}）的肾损伤病例。</hl>"
        f"<hl>对应NNE分别为{dep1['int']['thr_0.15']['NNE']:.2f}、{dep1['M4']['thr_0.15']['NNE']:.2f}与{dep1['eICU']['thr_0.15']['NNE']:.2f}，每100无事件患者日误报仅为{dep1['int']['thr_0.15']['FA_per_100_ptd']:.2f}、{dep1['M4']['thr_0.15']['FA_per_100_ptd']:.2f}与{dep1['eICU']['thr_0.15']['FA_per_100_ptd']:.2f}次</hl>（图 3f；表 2；补充表 S5）。"
        f"<hl>在第二层级重度升级阈值0.03下，三队列仅预警{dep3['int']['thr_0.03']['pct_stays_alerted']:.1f}%、{dep3['M4']['thr_0.03']['pct_stays_alerted']:.1f}%与{dep3['eICU']['thr_0.03']['pct_stays_alerted']:.1f}%的住院，即捕获{100*dep3['M4']['thr_0.03']['capture_rate']:.1f}%与{100*dep3['eICU']['thr_0.03']['capture_rate']:.1f}%的美国3期或透析事件（每100患者日误报{dep3['int']['thr_0.03']['FA_per_100_ptd']:.2f}、{dep3['M4']['thr_0.03']['FA_per_100_ptd']:.2f}与{dep3['eICU']['thr_0.03']['FA_per_100_ptd']:.2f}次）。</hl>"
        f"<hl>在中美全部三队列中，住院峰值预测风险自Q1至Q4呈单调院内死亡率阶梯：JinhuaNSICU由{out_c['int']['by_risk_quartile']['Q1']['mortality_pct']:.2f}%升至{out_c['int']['by_risk_quartile']['Q4']['mortality_pct']:.2f}%（{out_c['int']['mortality_fold_Q4_vs_Q1']:.1f}倍），MIMIC-IV由{out_c['M4']['by_risk_quartile']['Q1']['mortality_pct']:.2f}%升至{out_c['M4']['by_risk_quartile']['Q4']['mortality_pct']:.2f}%（{out_c['M4']['mortality_fold_Q4_vs_Q1']:.1f}倍），eICU-CRD由{out_c['eICU']['by_risk_quartile']['Q1']['mortality_pct']:.2f}%升至{out_c['eICU']['by_risk_quartile']['Q4']['mortality_pct']:.2f}%（{out_c['eICU']['mortality_fold_Q4_vs_Q1']:.1f}倍；图 3g）。</hl>"
        f"<hl>与高渗肾小管负荷机制一致，24小时无慢性肾脏病地标高渗剂量分析显示，未暴露、中低毫渗量与高于中位毫渗量三层患者后续任意肾损伤发生率在JinhuaNSICU（{osmo['Jinhua_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_No_osmo']['any_aki_pct']:.2f}%、{osmo['Jinhua_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_Low_mod_osmo']['any_aki_pct']:.2f}%与高于{osmo['Jinhua_v2']['landmark_24h_no_ckd_median_mosm']:.0f} mOsm组的{osmo['Jinhua_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_High_osmo']['any_aki_pct']:.2f}%）和MIMIC-IV（{osmo['MIMIC_IV_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_No_osmo']['any_aki_pct']:.2f}%、{osmo['MIMIC_IV_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_Low_mod_osmo']['any_aki_pct']:.2f}%与高于{osmo['MIMIC_IV_v2']['landmark_24h_no_ckd_median_mosm']:.0f} mOsm组的{osmo['MIMIC_IV_v2']['landmark_24h_no_ckd_tiers']['Landmark24h_NoCKD_High_osmo']['any_aki_pct']:.2f}%）均呈单调递增（补充表 S6）。</hl>"
    ),
    "[INSERT FIGURE 3 ABOUT HERE]",
    "### 发病前可干预预警提前量与亚组稳健性贯穿重症监护全程",
    (
        f"<hl>在工作阈值0.15捕获的肾损伤住院中，首次预警领先真实KDIGO 1期或透析发生的中位时间为：JinhuaNSICU {dep1['int']['thr_0.15']['lead_to_onset_median_h']:.1f}小时（四分位距{dep1['int']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['int']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f}小时）、MIMIC-IV {dep1['M4']['thr_0.15']['lead_to_onset_median_h']:.1f}小时（{dep1['M4']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['M4']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f}小时）、eICU-CRD {dep1['eICU']['thr_0.15']['lead_to_onset_median_h']:.1f}小时（{dep1['eICU']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['eICU']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f}小时</hl>；图 4a,b；表 2）。"
        f"<hl>即便将阳性检查点严格限制在距真实发病至少24小时之前，外部重度肾损伤AUROC在MIMIC-IV与eICU-CRD仍达{r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['full_model_auroc']:.3f}与{r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['full_model_auroc']:.3f}（无肌酐模型达{r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f}与{r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f}；补充表 S3）。</hl>"
        f"跨入科24至168小时连续6个24小时窗口，区分度在内部（精确置换Mann-Kendall P = {r04b['temporal_stability']['int_mk']['exact_two_sided_p']:.3f}）与MIMIC-IV（P = {r04b['temporal_stability']['M4_mk']['exact_two_sided_p']:.3f}）均无单调趋势，在eICU-CRD随早期轻症术后出科呈平缓过渡（{r04b['temporal_stability']['eICU_mk']['strata_aurocs'][0]:.3f}至{r04b['temporal_stability']['eICU_mk']['strata_aurocs'][-1]:.3f}，P = {r04b['temporal_stability']['eICU_mk']['exact_two_sided_p']:.3f}；图 4c）。"
        "跨MIMIC-IV各年代（2008至2022年）及年龄、性别、脑损伤亚型、基线慢性肾脏病、高渗治疗与金华入科意识水平等全部临床亚组，模型表现均保持一致（图 4d,e；补充表 S7）。"
    ),
    "[INSERT FIGURE 4 ABOUT HERE]",
    "### 生理归因揭示阈值下肌酐动力学锚定与神经-肾脏电解质负荷",
    (
        "留出集TreeSHAP归因揭示了双层级的互补生理特征（补充图 S1；补充图 S3a；补充表 S8）。"
        "第一层级广谱监测由肌酐较基线变化与比值同年龄、血钠、血小板、Charlson指数、血氯、白细胞、白蛋白、血糖及血磷协同驱动。"
        "第二层级重度预警更侧重急性血流动力学与代谢失稳，由肌酐轨迹、血钠、血糖、峰值心率、48小时尿素氮斜率、去甲肾上腺素启动及呼吸频率主导。"
        "<hl>TreeSHAP依赖曲线证实当肌酐与基线比值在1.05至1.45区间（低于KDIGO 1.50阈值）爬升时预测对数优势比已连续单调上升</hl>（补充图 S3b）。"
    ),
    "## 讨论",
    (
        f"<hl>仅基于中国神经外科重症常规数据流训练的每6小时肾损伤滚动监测引擎，在不重训决策树的条件下直接迁移至美国{us_hosps}家医院，并以{d_sc['M4_ge3']['auroc']:.3f}与{d_sc['eICU_ge3']['auroc']:.3f}的外部AUROC精准识别危及生命的3期肾损伤或透析事件。</hl>"
        f"<hl>跨体系迁移变异并非单纯由国界决定，而是主要源于医院间个体化差异：中美跨国任意肾损伤差值（{d_sc['int_ge1']['auroc'] - d_sc['eICU_ge1']['auroc']:.3f}）窄于美国国内{h_sum['evaluable_hospitals_ge20_pos']}家医院间的四分位跨度（{h_sum['auroc_iqr']:.3f}）。</hl>"
        f"<hl>分裂级缺失值路由避免了插补线性模型的跨国崩塌，而容量门控中国先验锚定静默更新在不共享外部数据、不重训树结构的前提下，将满20例事件中心的留出折中位|CITL|降低{h_sum['high_capacity_rel_reduction_pct']:.1f}%（{h_sum['high_capacity_transported_abs_citl_median']:.3f}至{h_sum['high_capacity_ridge2p_abs_citl_median']:.3f}），并在{h_cap['capacity_gated_policy_all57']['pct_non_degraded_or_improved_citl']:.1f}%的可评估医院中防止了小样本漂移。</hl>"
    ),
    (
        "从病理生理角度看，区分度自1期监测向3期及透析终点的大幅跃升源于脑损伤后轻重度肾功能异常的不同机制。"
        "神经重症病房内0.3 mg/dL的短暂肌酐波动常来自可逆的肾前性血液浓缩、高渗利尿或液体平衡波动，而非实质性肾小管坏死 [35,36]。"
        "相反，迫近的3期重度肾衰竭体现了高钠高氯高渗负荷、全身炎症反应、儿茶酚胺风暴与正压通气交汇引发的神经-肾脏多系统失代偿 [6,8,9]。"
        f"<hl>完全无肌酐消融与慢性肾脏病分层排除了单纯基线肾病混杂的解释：无既往慢性肾脏病患者在外部重度终点上仍保持23.5至24.7倍AUPRC富集，且完全剥离全部{ab['n_creatinine_removed']}项肌酐输入后外部重度肾损伤AUROC仍达{ab['endpoints']['ge3']['M4']['auroc_no_cr']:.3f}与{ab['endpoints']['ge3']['eICU']['auroc_no_cr']:.3f}（发病至少24小时前仍达{r04b['kinetic_anchoring_and_honest_24h']['M4']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f}与{r04b['kinetic_anchoring_and_honest_24h']['eICU']['ge3']['honest_ge24h_pre_onset']['no_cr_domain_auroc']:.3f}）。</hl>"
        "在常规肌酐可用时，将每次采血锚定于患者自身基线即可把1.05至1.45倍的亚阈值微幅漂移转化为个体化早期预警信号。"
    ),
    (
        "从生物医学信息学视角，八架构对比竞赛拓展了连续肾脏与重症预测的方法学边界 [16-19,37]。"
        "Tomašev等与Kim等在单一国家医疗体系内利用密集化验与尿量流训练深度循环或多任务连续网络，而近期神经重症研究多聚焦入院静态快照 [11,12,14,15]；本研究则专门评估了无尿量、无昏迷评分依赖的跨国零重训迁移。"
        "不同于Cao等的联邦堆叠或Allyn等的多库迁移学习需跨院更新模型参数 [20,22,38-40]，本架构完全冻结全部800棵决策树，并从正交实验上阐明了线性模型在不规则纵向电子病历中失效的根因 [23]。"
        f"<hl>由于向正则逻辑回归添加显式二值缺失掩码仍无法挽回外部性能（{nt['Missingness_Indicator_LR']['M4']['auroc']:.3f}与{nt['Missingness_Indicator_LR']['eICU']['auroc']:.3f}），而非线性Mask-MLP与Causal Mask-GRU恢复了外部迁移（{nt['Mask_GRU_Sequential']['M4']['auroc']:.3f}与{nt['Mask_GRU_Sequential']['eICU']['auroc']:.3f}），且分裂级缺失路由LightGBM在全美{e_grd['grid_hospitals']}家医院中拔得头筹（{d_sc['eICU_ge1']['auroc']:.3f}），跨国稳健性取决于采血节律与生理阈值间的层级条件交互而非简单加性缺失指示。</hl>"
    ),
    (
        "在临床应用上，双层级监测架构支持神经重症双向精准管理而非单向警报疲劳 [21,41]。"
        "<hl>跨越第一层级工作阈值（0.15；NNE约3，外部中位提前约20小时）可指导低风险肾保护干预，包括平衡晶体液替代、高渗上限复核、肾毒性药物排查及加密肌酐监测。</hl>"
        "跨越第二层级升级阈值（0.03；预警住院不超过5.2%，每100患者日误报约1次）可在脑水肿高峰前提前启动肾脏科会诊与连续性肾脏替代治疗准备。"
        "<hl>反之，持续低风险评分可锁定三队列院内死亡率均低于3%的Q1低危患者，配合亚毫秒级医院SQL推理安全减少冗余采血。</hl>"
    ),
    (
        "临床转化仍需审视若干方法学边界。"
        f"KDIGO分期仅依据血清肌酐与透析而未纳入逐小时尿量，可能遗漏孤立性少尿，但排除入科0至24小时既发少尿的外部敏感性分析给出了几乎一致的区分度（{d_sc['M4_ge1_uo_excl_sens']['auroc']:.3f}与{d_sc['eICU_ge1_uo_excl_sens']['auroc']:.3f}）。"
        f"<hl>尽管医嘱周期重构将金华留出集扩大至{t1['Jinhua_test_20']['stays']}例住院，内部留出重度事件数仍较少（{t1['Jinhua_test_20']['severe_aki_stays']}例），重度层级的统计精度主要依托开发集五折交叉验证（{t1['Jinhua_train_80']['severe_aki_stays']}例）及美国外部队列的{t1['MIMIC_IV_external']['severe_aki_stays']}例与{t1['eICU_CRD_external']['severe_aki_stays']}例重度事件。</hl>"
        "此外，公开数据库未收录连续颅内压波形，本研究定义了纯常规电子病历的性能底线，且院内静默校准需累积满20例本地事件后方可激活。"
        "开展前瞻性静默遥测并推进整群随机化肾保护束试验，是迈向发病前神经-肾脏协同保护的下一步临床路径。"
    ),
])

ZH_TAGGED_PARAS.extend([
    "## 结论",
    (
        f"<hl>仅基于中国神经外科重症常规数据流训练的每6小时梯度提升监测引擎，在不重训决策树的条件下稳健泛化至美国{us_hosps}家医院的{us_stays:,}例急性脑损伤住院。</hl>"
        "<hl>层级分裂缺失值路由与患者个体基线动力学锚定在多中心医疗场景下全面优于插补线性、缺失指示符线性及掩码神经基线，并在完全剥离全部肌酐特征后仍保持优异的重度肾损伤识别能力。</hl>"
        "<hl>鉴于跨体系迁移不确定性主要源于医院本地差异，将冻结树集成与容量门控中国先验锚定院内静默重校准相结合，可恢复医院级概率校准并在神经重症救治中提供近一天的发病前可干预时间窗。</hl>"
    ),
    "## 声明",
    "**伦理审批与知情同意：** JinhuaNSICU v1.2（国家基因组科学数据中心编号OMIX011033）经金华市中心医院伦理委员会批准并豁免去标识化回顾性数据知情同意。MIMIC-IV v3.1与eICU-CRD v2.0为经贝斯以色列女执事医疗中心与麻省理工学院机构审查委员会批准的受控去标识化公开数据库并豁免知情同意。本研究全部遵循《赫尔辛基宣言》及各数据库使用协议。",
    "**发表同意：** 不适用。",
    "**数据可用性：** JinhuaNSICU v1.2可通过国家基因组科学数据中心OMIX仓库公开获取（编号OMIX011033；https://ngdc.cncb.ac.cn/omix/release/OMIX011033）。MIMIC-IV v3.1（https://physionet.org/content/mimiciv/3.1/）与eICU-CRD v2.0（https://physionet.org/content/eicu-crd/2.0/）可通过PhysioNet向获授权研究者开放获取。",
    "<hl>**代码可用性：** 完整原始库提取、特征工程、冻结模型权重、院内静默重校准脚本及中英双语交互式风险计算器均已在 https://github.com/SJT503/abi-aki-risk-calculator 开源发布。</hl>",
    "**利益冲突：** 全体作者声明不存在任何利益冲突。",
    "<hl>**基金资助：** 本研究未获专项基金资助（The authors received no specific funding for this work.）。</hl>",
    "<hl>**作者贡献：** Jiangtao Sheng：概念构思、方法学、软件开发、正式分析、数据整理、可视化、初稿撰写、课题督导。Xueer Liu：数据整理、结果验证、调查研究、文稿审阅与修订。Runmin Lin：结果验证、正式分析、可视化、文稿审阅与修订。Qiaochu Sun：调查研究、方法学、结果验证、文稿审阅与修订。Xiaoxuan Chen：数据整理、结果验证、文稿审阅与修订。Kangsheng Li：课题督导、方法学、项目管理、文稿审阅与修订。Weiqiang Chen：概念构思、临床督导、项目管理、结果验证、文稿审阅与修订。Jiangtao Sheng与Weiqiang Chen共同访问并独立核实了手稿所报告的底层数据。全体作者均已阅读并批准最终定稿。</hl>",
    "**致谢：** 感谢构建并公开发布JinhuaNSICU、MIMIC-IV与eICU-CRD数据库的临床与工程团队。",
    "<hl>**写作过程中生成式人工智能与AI辅助技术使用声明：** 本研究作为科学评估对象的预测模型均为在本地Python环境中确定性执行、代码完全可审计的梯度提升树、回归与神经基线算法（详见方法节）。在手稿准备期间，作者仅使用Google Gemini（Google LLC）辅助改善英文语言清晰度与可读性；未使用任何生成式AI工具生成、修改或伪造临床数据、统计结果或科研图表，亦未向任何外部云端API传输患者数据。作者对全部文本进行了逐句人工核实与修订，并对发表内容的完整性与科学准确性承担全部责任。</hl>",
    "## 参考文献",
] + ref_block + [
    "## 图例",
    (
        f"**图 1. 对称三队列构建与零重训滚动监测架构。** "
        f"**a**，<hl>JinhuaNSICU v1.2（中国，80%开发集与20%患者分组独立留出集；{t1['Jinhua_pooled']['stays']:,}例住院，{t1['Jinhua_pooled']['unique_patients']:,}名唯一患者，{t1['Jinhua_pooled']['checkpoints']:,}个严格发病前6小时检查点）、MIMIC-IV v3.1（美国三甲中心外部验证；{t1['MIMIC_IV_external']['stays']:,}例住院，{t1['MIMIC_IV_external']['unique_patients']:,}名患者，{t1['MIMIC_IV_external']['checkpoints']:,}个检查点）与eICU-CRD v2.0（美国跨{e_grd['grid_hospitals']}家医院多中心外部验证；{t1['eICU_CRD_external']['stays']:,}例住院，{t1['eICU_CRD_external']['unique_patients']:,}名患者，{t1['eICU_CRD_external']['checkpoints']:,}个检查点）的对称纳排流程。</hl> "
        f"**b**，6小时滚动纵向预测管线：在每个严格发病前检查点t（入科24至168小时），<hl>由五折患者分组交叉验证自{sel_obj['n_candidates']}项候选中选出的{sel_obj['n_selected']}项常规特征（23类化验、6类生命体征及神经重症治疗，不含GCS与尿量）</hl>输入带分裂级缺失值路由与容量门控中国先验锚定静默逻辑重校准的冻结LightGBM集成，同步预测(t, t + 48 h]内第一层级任意肾损伤（KDIGO 1期及以上）与第二层级重度肾损伤（KDIGO 3期或肾脏替代治疗）。"
    ),
    (
        f"**图 2. 跨国区分效能、完全无肌酐全域消融与八架构对比竞赛。** "
        f"**a**，<hl>三队列在任意肾损伤、重度肾损伤（3期或RRT）及完全无肌酐重度肾损伤（剔除全部{ab['n_creatinine_removed']}项肌酐特征）上的检查点AUROC及1,000次唯一患者整群自助抽样分布小提琴与95%置信区间。</hl> "
        f"**b**，<hl>配对患者整群自助抽样AUROC增益分布（重度减任意肾损伤；滚动LightGBM减10变量临床逻辑回归）。</hl> "
        f"**c**，<hl>八种模型架构跨队列竞赛矩阵（原生缺失路由LightGBM与HistGBDT对比因果单向掩码门控循环单元Causal Mask-GRU、掩码多层感知机Mask-MLP、10变量临床与4变量静态回归、显式缺失指示符L2正则逻辑回归及中位数插补全特征L2正则逻辑回归）。</hl> "
        f"**d,e**，任意肾损伤（**d**，标出工作阈值0.15）与重度肾损伤（**e**，标出升级阈值0.03）的经验ROC曲线。 **f**，任意肾损伤经验精确率-召回率曲线、基线患病率、0.15工作阈值标记及相对基线提升倍数。"
    ),
    (
        f"**图 3. 跨国概率校准、容量门控院内静默更新、决策曲线净获益与院内死亡率分层。** "
        f"**a-c**，应用中国开发集锁定的折外逻辑重校准层后，JinhuaNSICU留出集（**a**）、MIMIC-IV（**b**）与eICU-CRD（**c**）的十分位校准可靠性曲线、95%二项置信带及底部预测概率直方图。 "
        f"**d**，0.05至0.50阈值概率区间内的决策曲线净获益（垂直虚线与标记点标示工作阈值0.15）。 "
        f"**e**，<hl>美国{h_sum['evaluable_hospitals_ge20_pos']}家eICU-CRD医院按本地事件容量分层（事件住院<20例，n = {h_cap['underpowered_lt20_event_stays']['n_hospitals']}；事件住院>=20例，n = {h_cap['capacity_met_ge20_event_stays']['n_hospitals']}，中位偏移下降{h_sum['high_capacity_rel_reduction_pct']:.1f}%，由{h_sum['high_capacity_transported_abs_citl_median']:.2f}降至{h_sum['high_capacity_ridge2p_abs_citl_median']:.2f}）在未触碰留出折上的院内绝对总体校准偏移（|CITL|）恢复对比（灰色为直接迁移中国校准层，青绿色为50%患者中国先验锚定静默更新）。</hl> "
        f"**f**，0.20至0.05阈值下住院预警比例（%）与发病前事件住院捕获率（%）帕累托前沿（空心黑圈标示工作阈值0.15）。 "
        f"**g**，<hl>三队列按住院峰值预测风险四分位（Q1最低至Q4最高）分层的院内死亡率（%）及95%置信区间。</hl>"
    ),
    (
        f"**图 4. 发病前超前预警时间分布、重症住院时间稳定性与临床亚组泛化。** "
        f"**a,b**，<hl>MIMIC-IV（**a**）与eICU-CRD（**b**）在0.05至0.20预警阈值下连续发病前超前预警时间的云雨图分布（横轴括号内为发病前事件住院捕获百分比，工作阈值0.15高亮）。</hl> "
        f"**c**，MIMIC-IV与eICU-CRD在入科后连续6个24小时窗口（中点36至156小时）的任意肾损伤AUROC、唯一患者自助抽样95%置信带及精确置换Mann-Kendall趋势统计量。 "
        f"**d,e**，<hl>MIMIC-IV（**d**）与eICU-CRD（**e**）12层临床亚组森林图、总体队列95%置信带及事件住院/总住院例数。</hl>"
    ),
    "## 补充图图例",
    "**补充图 S1. 第一层级与第二层级TreeSHAP生理归因分布。** JinhuaNSICU内部留出集上按每检查点绝对TreeSHAP贡献排序并按五类生理域着色的前15项预测因子分布（核密度小提琴与对数优势均值菱形）：第一层级任意肾损伤（**a**）与第二层级重度肾损伤（3期或肾脏替代治疗，**b**）。",
    f"**补充图 S2. 美国{h_sum['evaluable_hospitals_ge20_pos']}家eICU-CRD医院间区分度异质性。** 各院院内任意肾损伤AUROC排序分布（三角形大小对应院内事件住院数）、四分位带（{h_sum['auroc_p25']:.3f}-{h_sum['auroc_p75']:.3f}，跨度{h_sum['auroc_iqr']:.3f}）、医院中位线（{h_sum['auroc_median']:.3f}）、汇总eICU-CRD参考线（{d_sc['eICU_ge1']['auroc']:.3f}）及顶部边缘核密度小提琴。",
    "**补充图 S3. 内部留出集每检查点TreeSHAP特征分布与阈值下肌酐动力学锚定。** **a**，JinhuaNSICU内部留出集第一层级前20项特征的有符号TreeSHAP蜂群图（按特征内部百分位着色，灰色点代表未测量的原生缺失值）。 **b**，当前与基线血清肌酐比值在KDIGO 1.50诊断阈值以下的亚阈值TreeSHAP依赖曲线（单检查点散点、中位轨迹及四分位带）。",
])


def strip_hl(s: str) -> str:
    return s.replace("<hl>", "").replace("</hl>", "")


zh_md_lines = []
for p_txt in ZH_TAGGED_PARAS:
    zh_md_lines.append(strip_hl(p_txt))
    zh_md_lines.append("")
zh_md_path = MS_DIR / "MANUSCRIPT_v2_ZH.md"
zh_md_path.write_text("\n".join(zh_md_lines).strip() + "\n", encoding="utf-8")
print(f"[SAVED] Clean Chinese Markdown: {zh_md_path} ({zh_md_path.stat().st_size:,} bytes)", flush=True)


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


def lock_para(p, is_zh=False, space_before=0, space_after=6):
    pf = p.paragraph_format
    pf.line_spacing = 2.0
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    ea_font = "SimSun" if is_zh else "Times New Roman"
    for r in p.runs:
        r.font.name = "Times New Roman"
        rPr = r._element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            rFonts.set(qn(attr), "Times New Roman")
        rFonts.set(qn("w:eastAsia"), ea_font)
    return p


def add_tagged_para(doc, text, style="Normal", is_zh=False, enable_hl=True, space_before=0, space_after=6):
    p = doc.add_paragraph(style=style)
    hl_tokens = re.split(r"(<hl>.*?</hl>)", text, flags=re.DOTALL)
    for h_tok in hl_tokens:
        if not h_tok:
            continue
        is_hl = h_tok.startswith("<hl>") and h_tok.endswith("</hl>")
        inner = h_tok[4:-5] if is_hl else h_tok
        b_parts = re.split(r"(\*\*[^*]+\*\*)", inner)
        for bp in b_parts:
            if not bp:
                continue
            is_b = bp.startswith("**") and bp.endswith("**")
            clean_txt = bp[2:-2] if is_b else bp
            r = p.add_run(clean_txt)
            if is_b:
                r.bold = True
            if is_hl and enable_hl:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return lock_para(p, is_zh=is_zh, space_before=space_before, space_after=space_after)


def fmt_miqr(arr, dec=1):
    return f"{arr[0]:.{dec}f} ({arr[1]:.{dec}f}-{arr[2]:.{dec}f})"


def build_zh_tables():
    cs = [t1["Jinhua_train_80"], t1["Jinhua_test_20"], t1["MIMIC_IV_external"], t1["eICU_CRD_external"]]
    t1_h = ["基线特征 / 结局指标", "JinhuaNSICU 开发集 (80%)", "JinhuaNSICU 测试集 (20%)", "MIMIC-IV 外部验证 (美国)", "eICU-CRD 外部验证 (173院)"]
    t1_rows = [
        (["ICU住院数, n"] + [f"{c['stays']:,}" for c in cs], True),
        (["唯一患者数, n"] + [f"{c['unique_patients']:,}" for c in cs], True),
        (["严格发病前6小时检查点数, n"] + [f"{c['checkpoints']:,}" for c in cs], True),
        (["年龄, 岁, 中位数 (IQR)"] + [fmt_miqr(c["age_med_iqr"], 0) for c in cs], False),
        (["男性, %"] + [f"{c['male_pct']:.1f}%" for c in cs], False),
        (["Quan双编码Charlson合并症指数, 中位数 (IQR)"] + [fmt_miqr(c["charlson_med_iqr"], 0) for c in cs], True),
        (["基线慢性肾脏病, %"] + [f"{c['ckd_pct']:.1f}%" for c in cs], True),
        (["基线血清肌酐, mg/dL, 中位数 (IQR)"] + [fmt_miqr(c["cr_base_med_iqr"], 2) for c in cs], False),
        (["创伤性脑损伤, %"] + [f"{c['subtype_pct'].get('TBI', 0.0):.1f}%" for c in cs], False),
        (["脑出血或蛛网膜下腔出血, %"] + [f"{c['subtype_pct'].get('ICH', 0.0) + c['subtype_pct'].get('SAH', 0.0):.1f}%" for c in cs], False),
        (["缺血性或其他急性脑损伤, %"] + [f"{100.0 - c['subtype_pct'].get('TBI', 0.0) - c['subtype_pct'].get('ICH', 0.0) - c['subtype_pct'].get('SAH', 0.0):.1f}%" for c in cs], False),
        (["监测网格内有创机械通气暴露, %"] + [f"{c['vent_exposed_pct']:.1f}%" for c in cs], False),
        (["高渗脱水治疗（甘露醇或高渗盐水）, %"] + [f"{c['osmo_exposed_pct']:.1f}%" for c in cs], True),
        (["ICU住院时长, 天, 中位数 (IQR)"] + [fmt_miqr(c["icu_los_d_med_iqr"], 2) for c in cs], False),
        (["院内死亡, n (%)"] + [f"{c['hosp_mortality_n']:,} ({c['hosp_mortality_pct']:.1f}%)" for c in cs], True),
        (["任意AKI (>=1期或RRT, 48 h), 住院例数 (%)"] + [f"{c['any_aki_stays']:,} ({c['any_aki_stays_pct']:.1f}%)" for c in cs], True),
        (["任意AKI阳性检查点数, n"] + [f"{c['any_aki_ckpt']:,}" for c in cs], True),
        (["2期及以上AKI (48 h), 住院例数 / 检查点数"] + [f"{c['stage2plus_stays']:,} / {c['stage2plus_ckpt']:,}" for c in cs], True),
        (["重度AKI (3期或RRT, 48 h), 住院例数 (%)"] + [f"{c['severe_aki_stays']:,} ({c['severe_aki_stays_pct']:.1f}%)" for c in cs], True),
        (["重度AKI阳性检查点数, n"] + [f"{c['severe_aki_ckpt']:,}" for c in cs], True),
    ]

    t2_h = ["预测终点 / 性能与临床效用指标", "JinhuaNSICU 留出测试集 (20%)", "MIMIC-IV v3.1 外部验证", "eICU-CRD v2.0 外部验证 (173院)"]
    t2_rows = []
    for ep, lbl, hl_flag in [
        ("ge1", "第一层级：任意AKI (>=1期或RRT, 48 h)", True),
        ("ge2", "中间层级：2期及以上AKI (48 h)", True),
        ("ge3", "第二层级：重度AKI (3期或RRT, 48 h)", True),
    ]:
        di, dm, de = d_sc[f"int_{ep}"], d_sc[f"M4_{ep}"], d_sc[f"eICU_{ep}"]
        t2_rows.append(([f"{lbl} - 事件住院数 / 阳性检查点数", f"{di['event_stays']} / {di['pos_ckpt']:,}", f"{dm['event_stays']:,} / {dm['pos_ckpt']:,}", f"{de['event_stays']:,} / {de['pos_ckpt']:,}"], hl_flag))
        t2_rows.append(([f"{lbl} - AUROC (95% CI)", f"{di['auroc']:.3f} ({di['auroc_ci'][0]:.3f}-{di['auroc_ci'][1]:.3f})", f"{dm['auroc']:.3f} ({dm['auroc_ci'][0]:.3f}-{dm['auroc_ci'][1]:.3f})", f"{de['auroc']:.3f} ({de['auroc_ci'][0]:.3f}-{de['auroc_ci'][1]:.3f})"], hl_flag))
        t2_rows.append(([f"{lbl} - AUPRC (较基线患病率提升倍数)", f"{di['auprc']:.3f} ({di['auprc_fold_over_prev']:.1f}x)", f"{dm['auprc']:.3f} ({dm['auprc_fold_over_prev']:.1f}x)", f"{de['auprc']:.3f} ({de['auprc_fold_over_prev']:.1f}x)"], hl_flag))
    ab3 = ab["endpoints"]["ge3"]
    t2_rows.extend([
        (["完全无肌酐全域消融（0项肌酐特征，221项常规特征）重度AKI - AUROC (95% CI)",
          f"{ab3['int']['auroc_no_cr']:.3f} ({ab3['int']['auroc_ci_no_cr'][0]:.3f}-{ab3['int']['auroc_ci_no_cr'][1]:.3f})",
          f"{ab3['M4']['auroc_no_cr']:.3f} ({ab3['M4']['auroc_ci_no_cr'][0]:.3f}-{ab3['M4']['auroc_ci_no_cr'][1]:.3f})",
          f"{ab3['eICU']['auroc_no_cr']:.3f} ({ab3['eICU']['auroc_ci_no_cr'][0]:.3f}-{ab3['eICU']['auroc_ci_no_cr'][1]:.3f})"], True),
        (["八架构竞赛：LightGBM / Causal Mask-GRU / 缺失指示符LR / 插补LR（任意AKI AUROC）",
          f"{d_sc['int_ge1']['auroc']:.3f} / {nt['Mask_GRU_Sequential']['int']['auroc']:.3f} / {nt['Missingness_Indicator_LR']['int']['auroc']:.3f} / {tourn['Full_Penalized_LR']['int']['auroc']:.3f}",
          f"{d_sc['M4_ge1']['auroc']:.3f} / {nt['Mask_GRU_Sequential']['M4']['auroc']:.3f} / {nt['Missingness_Indicator_LR']['M4']['auroc']:.3f} / {tourn['Full_Penalized_LR']['M4']['auroc']:.3f}",
          f"{d_sc['eICU_ge1']['auroc']:.3f} / {nt['Mask_GRU_Sequential']['eICU']['auroc']:.3f} / {nt['Missingness_Indicator_LR']['eICU']['auroc']:.3f} / {tourn['Full_Penalized_LR']['eICU']['auroc']:.3f}"], True),
        (["任意AKI零重训迁移重校准斜率 / ECE（中国开发集5折OOF校准层）",
          f"{cal['ge1']['int']['recal_transported']['slope']:.2f} / {cal['ge1']['int']['recal_transported']['ece']:.3f}",
          f"{cal['ge1']['M4']['recal_transported']['slope']:.2f} / {cal['ge1']['M4']['recal_transported']['ece']:.3f}",
          f"{cal['ge1']['eICU']['recal_transported']['slope']:.2f} / {cal['ge1']['eICU']['recal_transported']['ece']:.3f}"], True),
        (["第一层级工作阈值0.15 - 发病前事件住院捕获例数 (%)",
          f"{dep1['int']['thr_0.15']['n_captured_stays']:,} ({100*dep1['int']['thr_0.15']['capture_rate']:.1f}%)",
          f"{dep1['M4']['thr_0.15']['n_captured_stays']:,} ({100*dep1['M4']['thr_0.15']['capture_rate']:.1f}%)",
          f"{dep1['eICU']['thr_0.15']['n_captured_stays']:,} ({100*dep1['eICU']['thr_0.15']['capture_rate']:.1f}%)"], True),
        (["第一层级工作阈值0.15 - NNE / 每100无事件患者日误报次数",
          f"{dep1['int']['thr_0.15']['NNE']:.2f} / {dep1['int']['thr_0.15']['FA_per_100_ptd']:.2f}",
          f"{dep1['M4']['thr_0.15']['NNE']:.2f} / {dep1['M4']['thr_0.15']['FA_per_100_ptd']:.2f}",
          f"{dep1['eICU']['thr_0.15']['NNE']:.2f} / {dep1['eICU']['thr_0.15']['FA_per_100_ptd']:.2f}"], True),
        (["第一层级工作阈值0.15 - 发病前超前预警时间, 中位数 (IQR) 小时",
          f"{dep1['int']['thr_0.15']['lead_to_onset_median_h']:.1f} ({dep1['int']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['int']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f})",
          f"{dep1['M4']['thr_0.15']['lead_to_onset_median_h']:.1f} ({dep1['M4']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['M4']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f})",
          f"{dep1['eICU']['thr_0.15']['lead_to_onset_median_h']:.1f} ({dep1['eICU']['thr_0.15']['lead_to_onset_iqr_h'][0]:.1f}-{dep1['eICU']['thr_0.15']['lead_to_onset_iqr_h'][1]:.1f})"], True),
        (["院内死亡率分层：住院峰值预测风险 Q1 至 Q4（相对倍数）",
          f"{out_c['int']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {out_c['int']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['int']['mortality_fold_Q4_vs_Q1']:.1f}x)",
          f"{out_c['M4']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {out_c['M4']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['M4']['mortality_fold_Q4_vs_Q1']:.1f}x)",
          f"{out_c['eICU']['by_risk_quartile']['Q1']['mortality_pct']:.2f}% -> {out_c['eICU']['by_risk_quartile']['Q4']['mortality_pct']:.2f}% ({out_c['eICU']['mortality_fold_Q4_vs_Q1']:.1f}x)"], True),
    ])
    return (t1_h, t1_rows), (t2_h, t2_rows)


def add_three_line_table_hl(doc, caption, headers, rows_with_hl, is_zh=True, enable_hl=True):
    cap_tag = f"<hl>**{caption}**</hl>" if enable_hl else f"**{caption}**"
    add_tagged_para(doc, cap_tag, is_zh=is_zh, enable_hl=enable_hl, space_before=8, space_after=4)
    tbl = doc.add_table(rows=1 + len(rows_with_hl), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none"/><w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    ))
    for c_i, h_txt in enumerate(headers):
        cell = tbl.rows[0].cells[c_i]
        p = cell.paragraphs[0]
        p.text = ""
        r = p.add_run(str(h_txt))
        r.bold = True
        r.font.size = Pt(9.5)
        lock_para(p, is_zh=is_zh, space_before=2, space_after=2)
        cell._tc.get_or_add_tcPr().append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>'
        ))
    for r_i, (row_vals, row_hl) in enumerate(rows_with_hl, 1):
        for c_i, val in enumerate(row_vals):
            cell = tbl.rows[r_i].cells[c_i]
            p = cell.paragraphs[0]
            p.text = ""
            r = p.add_run(str(val))
            r.font.size = Pt(9.0)
            if row_hl and enable_hl:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            lock_para(p, is_zh=is_zh, space_before=1, space_after=1)
    add_tagged_para(doc, "", is_zh=is_zh, enable_hl=False, space_before=0, space_after=4)


def build_zh_review_docx(out_path: Path, journal_label: str, enable_hl: bool = True):
    doc = new_locked_doc()
    (t1_h, t1_rows), (t2_h, t2_rows) = build_zh_tables()
    for p_txt in ZH_TAGGED_PARAS:
        s = p_txt.strip()
        if s.startswith("# "):
            add_tagged_para(doc, s[2:].strip(), style="Heading 1", is_zh=True, enable_hl=enable_hl, space_before=0, space_after=6)
            add_tagged_para(doc, f"**英文定稿标题：** <hl>{EN_TITLE}</hl>", is_zh=True, enable_hl=enable_hl, space_before=0, space_after=4)
            add_tagged_para(doc, "Jiangtao Sheng¹*, Xueer Liu¹, Runmin Lin¹, Qiaochu Sun¹, Xiaoxuan Chen¹, Kangsheng Li¹, Weiqiang Chen²*", is_zh=True, enable_hl=False, space_before=0, space_after=4)
            add_tagged_para(
                doc,
                "<hl>¹ 汕头大学医学院微生物学与免疫学教研室，广东汕头 515041（Department of Microbiology and Immunology, Shantou University Medical College）</hl>；"
                "<hl>² 汕头大学医学院第一附属医院神经外科，广东汕头 515041（Department of Neurosurgery, The First Affiliated Hospital of Shantou University Medical College）</hl>。"
                f"*通讯作者：Jiangtao Sheng, PhD（jtsheng@stu.edu.cn；ORCID: {ORCID_SHENG}）；Weiqiang Chen, MD（wqchen@stu.edu.cn；ORCID: {ORCID_CHEN}）。",
                is_zh=True,
                enable_hl=enable_hl,
                space_before=0,
                space_after=6,
            )
            if enable_hl:
                add_tagged_para(
                    doc,
                    f"<hl>**【PI 审阅说明 · 适配期刊：{journal_label}】** 本中文审阅稿与英文定稿（MANUSCRIPT.docx）逐段、逐数字、逐图表、逐文献（[1]–[41]）100% 镜像对应，并已完成五角色评审团核心矛盾整改与全文逐行去 AI 化润色。黄色高亮处为相较于旧版 IJMI 投稿稿（IJMEDI-D-26-06557）实质升级的内容（含突出信息学发现的新标题与六句沙漏摘要、三大原始库直提 24,193 例住院 / 269,000 个严格发病前检查点、8 架构正交缺失值与因果 Mask-GRU / Mask-MLP 竞赛、完全无肌酐消融与去 CKD 分层验证、容量门控中国先验锚定院内静默更新数学目标函数、24h 无 CKD 地标高渗毫渗量梯度及无专项基金声明）。正式投稿上传请使用同目录下无高亮的 MANUSCRIPT.docx 或 Manuscript_Blinded_Clean_For_Upload.docx。</hl>",
                    is_zh=True,
                    enable_hl=True,
                    space_before=2,
                    space_after=8,
                )
            continue
        if s.startswith("## "):
            add_tagged_para(doc, s[3:].strip(), style="Heading 2", is_zh=True, enable_hl=False, space_before=10, space_after=6)
            continue
        if s.startswith("### "):
            add_tagged_para(doc, s[4:].strip(), style="Heading 3", is_zh=True, enable_hl=False, space_before=8, space_after=4)
            continue
        if s == "[INSERT TABLE 1 ABOUT HERE]":
            add_three_line_table_hl(
                doc,
                "表 1. 开发队列与两大美国跨国外部验证队列的基线人口学、急性脑损伤亚型、重症暴露及纵向急性肾损伤终点分布",
                t1_h,
                t1_rows,
                is_zh=True,
                enable_hl=enable_hl,
            )
            continue
        if s == "[INSERT TABLE 2 ABOUT HERE]":
            add_three_line_table_hl(
                doc,
                "表 2. 跨国零重训区分效能、完全无肌酐全域消融、八架构对比、概率重校准、发病前预警负荷及院内死亡率分层",
                t2_h,
                t2_rows,
                is_zh=True,
                enable_hl=enable_hl,
            )
            continue
        add_tagged_para(doc, s, style="Normal", is_zh=True, enable_hl=enable_hl, space_before=0, space_after=6)
    doc.save(out_path)
    print(f"[SAVED] Chinese DOCX ({'Yellow-Highlighted' if enable_hl else 'Clean'}): {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)


def build_en_yellow_review_docx(clean_src_docx: Path, out_path: Path):
    """Sentence-level surgical yellow-highlighting of Route B v2 & IEEE JBHI upgrades on a copy of clean MANUSCRIPT.docx."""
    doc = Document(clean_src_docx)
    sent_triggers = (
        "missingness-routed", "24,193", "269,000", "4,382", "65,490", "9,879", "108,297", "9,932", "95,213",
        "173", "174", "19,811", "236", "377", "221", "0.804", "0.701", "0.706", "0.844", "0.812", "0.821", "0.790",
        "0.793", "0.830", "0.878", "eight-architecture", "eight-model", "histgbdt", "mask-mlp", "mask-gru",
        "missingness-indicator", "missingness routing", "creatinine-free", "silent-mode", "capacity-gated",
        "0.441", "0.397", "0.287", "0.187", "0.171", "86.0%", "23.5", "24.7", "494", "549",
        "20.6", "20.4", "2.46", "2.90", "40.4-fold", "11.1-fold", "10.0-fold", "quartile", "treeshap dependence",
        "no specific funding", "generative ai", "quan charlson", "29 physiological", "120 minutes", "strictly prior to",
        "ieee j biomed health inform", "department of microbiology",
    )
    hl_sents = 0
    for p in doc.paragraphs:
        if p.style.name == "Heading 1":
            for r in p.runs:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            hl_sents += 1
            continue
        if p.style.name.startswith("Heading") or not p.text.strip():
            continue
        txt = p.text
        sents = re.split(r"(?<=[.!?])\s+", txt)
        if len(sents) <= 1:
            if any(k in txt.lower() for k in sent_triggers):
                for r in p.runs:
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                hl_sents += 1
            continue
        has_inline_bold = any(bool(r.bold) for r in p.runs) and not all(bool(r.bold) for r in p.runs)
        if has_inline_bold:
            if any(k in txt.lower() for k in sent_triggers):
                for r in p.runs:
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                hl_sents += 1
        else:
            p.text = ""
            for idx_s, s_part in enumerate(sents):
                sep = "" if idx_s == len(sents) - 1 else " "
                r = p.add_run(s_part + sep)
                if any(k in s_part.lower() for k in sent_triggers):
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                    hl_sents += 1
            lock_para(p, is_zh=False, space_before=0, space_after=6)

    for tbl in doc.tables:
        for r_idx, row in enumerate(tbl.rows):
            if r_idx == 0:
                continue
            row_txt = " ".join(c.text for c in row.cells).lower()
            if any(k in row_txt for k in ("stays", "patients", "checkpoints", "charlson", "chronic kidney", "osmotherapy", "mortality", "aki", "threshold", "ablation", "slope")):
                for cell in row.cells:
                    for p in cell.paragraphs:
                        for r in p.runs:
                            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    doc.save(out_path)
    print(f"[SAVED] English Sentence-Level Yellow-Highlighted Review DOCX ({hl_sents} revised sentences highlighted): {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    build_zh_review_docx(JBHI_DIR / "MANUSCRIPT_IEEE_JBHI_v2_中文审阅版_修改高亮.docx", "IEEE Journal of Biomedical and Health Informatics (主投)", enable_hl=True)
    build_zh_review_docx(JBHI_DIR / "MANUSCRIPT_IEEE_JBHI_v2_中文审阅版_清稿.docx", "IEEE Journal of Biomedical and Health Informatics (主投)", enable_hl=False)
    build_zh_review_docx(CMPB_DIR / "MANUSCRIPT_CMPB_v2_中文审阅版_修改高亮.docx", "Computer Methods and Programs in Biomedicine (第一备选)", enable_hl=True)
    build_zh_review_docx(CMPB_DIR / "MANUSCRIPT_CMPB_v2_中文审阅版_清稿.docx", "Computer Methods and Programs in Biomedicine (第一备选)", enable_hl=False)
    build_en_yellow_review_docx(JBHI_DIR / "MANUSCRIPT.docx", JBHI_DIR / "MANUSCRIPT_IEEE_JBHI_v2_EN_YellowHighlighted_Review.docx")
    build_en_yellow_review_docx(CMPB_DIR / "MANUSCRIPT.docx", CMPB_DIR / "MANUSCRIPT_CMPB_v2_EN_YellowHighlighted_Review.docx")
    print("=== ALL CHINESE & ENGLISH YELLOW-HIGHLIGHTED REVIEW MANUSCRIPTS GENERATED ===", flush=True)

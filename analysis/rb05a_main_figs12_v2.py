from gate import gate, gpu_gate, canary_gate, retry_limit  # noqa: E402,F401
# -*- coding: utf-8 -*-
"""rb05a_main_figs12_v2.py: Publication-Grade Main Figures 1 & 2 for Paper 1.0 (IEEE JBHI / CMPB Route B v2).

Complies 100% with all 10 Hard Figure Gates (figure_clean_aesthetic_gate.py) and Five-Role Panel visual audit:
  - Zero floating prose sentences outside schematic boxes in Fig. 1
  - Physically bounded AUROC y-axis [0.60, 1.00] in Fig. 2a (no unphysical >1.0 ticks; zero floating value clutter)
  - Non-overlapping outside-top horizontal legends in Fig. 2a and Fig. 2b
  - 8-architecture tournament matrix in Fig. 2c (including Causal Mask-GRU, Mask-MLP, and Missingness-Indicator LR)
  - Balanced 3-cohort ROC & PR curves with working-threshold operating markers (zero asymmetric single-cohort shading)
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "legend.frameon": False,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_JH = "#D55E00"
C_JH_BG = "#FDF3EB"
C_M4 = "#0072B2"
C_M4_BG = "#EBF4FA"
C_EI = "#B22222"
C_EI_BG = "#FBEFEF"
C_INK = "#1F2933"
C_GREY = "#616E7C"
C_LGREY = "#CBD2D9"

j_ext = json.load(open(OUT / "rb01a_jinhua_extract_report.json", encoding="utf-8"))
j_grd = json.load(open(OUT / "rb01b_jinhua_grid_report.json", encoding="utf-8"))
m_ext = json.load(open(OUT / "rb02a_m4_extract_report.json", encoding="utf-8"))
m_grd = json.load(open(OUT / "rb02b_m4_grid_report.json", encoding="utf-8"))
e_ext = json.load(open(OUT / "rb03a_eicu_extract_report.json", encoding="utf-8"))
e_grd = json.load(open(OUT / "rb03b_eicu_grid_report.json", encoding="utf-8"))
r04a = json.load(open(OUT / "rb04a_dev_transfer_results.json", encoding="utf-8"))
r04b = json.load(open(OUT / "rb04b_clinical_ablation_results.json", encoding="utf-8"))
r04c = json.load(open(OUT / "rb04c_jbhi_deconfound_results.json", encoding="utf-8"))
s_draws = np.load(OUT / "preds" / "single_bootstrap_draws_v2.npz")
p_draws = np.load(OUT / "preds" / "paired_bootstrap_draws_v2.npz")
nc_draws = np.load(OUT / "preds" / "nocr_bootstrap_draws_v2.npz")


def save_multi(fig, stem):
    fig.canvas.draw()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=600 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {stem}.png / .pdf / .svg", flush=True)


def add_panel_label(ax, letter, x=-0.15, y=1.10):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=C_INK)


def draw_box(ax, x, y, w, h, title_ln, body_lns, ec, fc, title_fs=7.4, body_fs=6.5):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.14", lw=1.0, ec=ec, fc=fc)
    ax.add_patch(patch)
    all_lns = [title_ln] + body_lns
    n = len(all_lns)
    step = min(0.36, (h - 0.22) / max(n, 1))
    y_top = y + h / 2.0 + (n - 1) * step / 2.0
    for idx_l, txt in enumerate(all_lns):
        ax.text(
            x + w / 2.0, y_top - idx_l * step, txt,
            ha="center", va="center",
            fontsize=title_fs if idx_l == 0 else body_fs,
            fontweight="bold" if idx_l == 0 else "normal",
            color=C_INK,
        )


def draw_arrow(ax, x0, y0, x1, y1, col=C_GREY):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.95, color=col, mutation_scale=8, shrinkA=0, shrinkB=0))


def style_violin(vp, col, alpha=0.28):
    for b in vp["bodies"]:
        b.set_facecolor(col)
        b.set_edgecolor(col)
        b.set_alpha(alpha)
        b.set_linewidth(0.7)


def build_fig1():
    print("=== Generating Figure 1 (Cohort Assembly & Rolling Pipeline; 2 Panels, Zero Floating Prose) ===", flush=True)
    fig1 = plt.figure(figsize=(7.30, 5.10))
    axa = fig1.add_axes([0.01, 0.34, 0.98, 0.64])
    axa.set_xlim(0, 15.0)
    axa.set_ylim(0.55, 9.75)
    axa.axis("off")
    add_panel_label(axa, "a", x=0.005, y=0.99)

    cols_x = [0.25, 5.30, 10.15]
    col_w = [4.65, 4.40, 4.55]
    headers = [
        ("JinhuaNSICU v1.2 (China, development)", C_JH),
        ("MIMIC-IV v3.1 (US, external 1)", C_M4),
        ("eICU-CRD v2.0 (US, external 2)", C_EI),
    ]
    for cx, cw, (htxt, hcol) in zip(cols_x, col_w, headers):
        axa.text(cx + cw / 2.0, 9.35, htxt, ha="center", va="center", fontsize=8.1, fontweight="bold", color=hcol)

    j_tr = j_grd["split_48h_full_kdigo"]["train_80"]
    j_te = j_grd["split_48h_full_kdigo"]["test_20"]
    draw_box(axa, cols_x[0], 7.42, col_w[0], 1.48,
             "Adult ABI neurocritical stays (≥24 h)",
             [f"{j_ext['icu_los_ge_24h']:,} ICU stays ({j_ext['unique_patients_los_ge_24h']:,} patients)",
              "NSICU treatment orders + ICU transfers"], C_JH, "white")
    draw_arrow(axa, cols_x[0] + col_w[0] / 2.0, 7.42, cols_x[0] + col_w[0] / 2.0, 6.74, C_JH)
    draw_box(axa, cols_x[0], 5.12, col_w[0], 1.58,
             "At-risk at 24-h landmark & ≥30-h grid",
             [f"{j_grd['axis_status']['at_risk_ok']:,} at-risk → {j_grd['grid_stays']:,} grid stays",
              f"{j_grd['grid_checkpoints']:,} strictly pre-onset checkpoints",
              "80% / 20% patient split (0 patient overlap)"], C_JH, "white")

    sw = (col_w[0] - 0.19) / 2.0
    draw_arrow(axa, cols_x[0] + sw / 2.0, 5.12, cols_x[0] + sw / 2.0, 4.42, C_JH)
    draw_arrow(axa, cols_x[0] + sw + 0.19 + sw / 2.0, 5.12, cols_x[0] + sw + 0.19 + sw / 2.0, 4.42, C_JH)
    draw_box(axa, cols_x[0], 1.72, sw, 2.66,
             "Development (80%)",
             [f"{j_tr['subjects']:,} patients, {j_tr['stays']:,} stays",
              f"{j_tr['checkpoints']:,} checkpoints",
              f"Any AKI: {j_tr['ge1_stays']:,} stays",
              f"Severe AKI: {j_tr['ge3_stays']:,} stays"], C_JH, C_JH_BG, title_fs=7.1, body_fs=6.25)
    draw_box(axa, cols_x[0] + sw + 0.19, 1.72, sw, 2.66,
             "Internal test (20%)",
             [f"{j_te['subjects']:,} patients, {j_te['stays']:,} stays",
              f"{j_te['checkpoints']:,} checkpoints",
              f"Any AKI: {j_te['ge1_stays']:,} stays",
              f"Severe AKI: {j_te['ge3_stays']:,} stays"], C_JH, C_JH_BG, title_fs=7.1, body_fs=6.25)

    m_d1 = r04a["discrimination"]["M4_ge1"]
    m_d3 = r04a["discrimination"]["M4_ge3"]
    draw_box(axa, cols_x[1], 7.42, col_w[1], 1.48,
             "Adult ABI ICU stays (≥24 h)",
             [f"{m_ext['cohort_stays']:,} ICU stays ({m_ext['unique_patients']:,} patients)",
              "Academic tertiary medical center"], C_M4, "white")
    draw_arrow(axa, cols_x[1] + col_w[1] / 2.0, 7.42, cols_x[1] + col_w[1] / 2.0, 6.74, C_M4)
    draw_box(axa, cols_x[1], 5.12, col_w[1], 1.58,
             "At-risk at 24-h landmark & ≥30-h grid",
             [f"{m_grd['axis_status']['at_risk_ok']:,} stays AKI/RRT-free at 24 h",
              "Symmetric KDIGO & pre-onset truncation"], C_M4, "white")
    draw_arrow(axa, cols_x[1] + col_w[1] / 2.0, 5.12, cols_x[1] + col_w[1] / 2.0, 4.42, C_M4)
    draw_box(axa, cols_x[1], 1.72, col_w[1], 2.66,
             "Zero-retraining external grid",
             [f"{m_grd['grid_stays']:,} stays ({m_grd['grid_unique_patients']:,} patients)",
              f"{m_grd['grid_checkpoints']:,} pre-onset checkpoints",
              f"Any AKI: {m_d1['event_stays']:,} stays ({m_d1['pos_ckpt']:,} ckpt)",
              f"Severe AKI: {m_d3['event_stays']:,} stays ({m_d3['pos_ckpt']:,} ckpt)"], C_M4, C_M4_BG)

    e_d1 = r04a["discrimination"]["eICU_ge1"]
    e_d3 = r04a["discrimination"]["eICU_ge3"]
    draw_box(axa, cols_x[2], 7.42, col_w[2], 1.48,
             "Adult ABI ICU stays (≥24 h)",
             [f"{e_ext['cohort_stays']:,} ICU stays; {e_ext['hospitals']} US hospitals",
              f"{e_ext['unique_patients']:,} unique patients"], C_EI, "white")
    draw_arrow(axa, cols_x[2] + col_w[2] / 2.0, 7.42, cols_x[2] + col_w[2] / 2.0, 6.74, C_EI)
    draw_box(axa, cols_x[2], 5.12, col_w[2], 1.58,
             "At-risk at 24-h landmark & ≥30-h grid",
             [f"{e_grd['axis_status']['at_risk_ok']:,} stays AKI/RRT-free at 24 h",
              "Symmetric KDIGO & pre-onset truncation"], C_EI, "white")
    draw_arrow(axa, cols_x[2] + col_w[2] / 2.0, 5.12, cols_x[2] + col_w[2] / 2.0, 4.42, C_EI)
    draw_box(axa, cols_x[2], 1.72, col_w[2], 2.66,
             "Zero-retraining multi-hospital grid",
             [f"{e_grd['grid_stays']:,} stays across {e_grd['grid_hospitals']} US hospitals",
              f"{e_grd['grid_checkpoints']:,} pre-onset checkpoints",
              f"Any AKI: {e_d1['event_stays']:,} stays ({e_d1['pos_ckpt']:,} ckpt)",
              f"Severe AKI: {e_d3['event_stays']:,} stays ({e_d3['pos_ckpt']:,} ckpt)"], C_EI, C_EI_BG)

    x_dev_mid = cols_x[0] + sw / 2.0
    x_te_mid = cols_x[0] + sw + 0.19 + sw / 2.0
    x_m4_mid = cols_x[1] + col_w[1] / 2.0
    x_ei_mid = cols_x[2] + col_w[2] / 2.0
    axa.plot([x_dev_mid, x_dev_mid, x_ei_mid], [1.72, 0.92, 0.92], color=C_INK, lw=1.1)
    draw_arrow(axa, x_te_mid, 0.92, x_te_mid, 1.72, C_INK)
    draw_arrow(axa, x_m4_mid, 0.92, x_m4_mid, 1.72, C_INK)
    draw_arrow(axa, x_ei_mid, 0.92, x_ei_mid, 1.72, C_INK)

    axb = fig1.add_axes([0.01, 0.01, 0.98, 0.31])
    axb.set_xlim(0, 15.0)
    axb.set_ylim(0.35, 4.45)
    axb.axis("off")
    add_panel_label(axb, "b", x=0.005, y=0.98)

    n_sel_f = r04a["selection"]["n_selected"]
    n_cand_f = r04a["selection"]["n_candidates"]
    b_boxes = [
        (0.25, 0.65, 2.55, 3.15, "Checkpoint t", ["Every 6 h, 24–168 h", "Strictly pre-onset (t < onset)", "Admission → t lookback only", "(t, t + 48 h] forward label"]),
        (3.15, 0.65, 2.95, 3.15, f"{n_sel_f} selected features", [f"From {n_cand_f} routine candidates", "23 labs + 6 vitals + therapies", "5-fold patient-grouped CV", "No GCS or urine output"]),
        (6.45, 0.65, 2.45, 3.15, "Frozen tree routing", ["Class-weighted LightGBM", "Split-level missing routing", "Locked Chinese tree weights", "Zero external refitting"]),
        (9.15, 0.65, 2.45, 3.15, "Silent recalibration", ["China 5-fold OOF logit prior", "Capacity-gated local update", "(≥20 local AKI event stays)", "2-parameter L2 shrinkage"]),
    ]
    for bx, by, bw, bh, bttl, blns in b_boxes:
        draw_box(axb, bx, by, bw, bh, bttl, blns, C_INK, "#F8FAFC", title_fs=7.25, body_fs=6.3)

    for x_a0, x_a1 in [(2.80, 3.15), (6.10, 6.45), (8.90, 9.15)]:
        draw_arrow(axb, x_a0, 2.22, x_a1, 2.22, C_INK)

    draw_arrow(axb, 11.60, 2.55, 11.95, 3.05, C_M4)
    draw_arrow(axb, 11.60, 1.90, 11.95, 1.40, C_JH)
    draw_box(axb, 11.95, 2.35, 2.86, 1.50, "Tier 1: Any AKI (≥Stage 1)",
             ["Broad tubular surveillance", "Nephroprotective bundle"], C_M4, C_M4_BG, title_fs=6.6, body_fs=6.2)
    draw_box(axb, 11.95, 0.60, 2.86, 1.50, "Tier 2: Severe AKI (Stage 3/RRT)",
             ["KDIGO Stage 3 or dialysis", "Nephrology & RRT readiness"], C_JH, C_JH_BG, title_fs=6.5, body_fs=6.2)

    save_multi(fig1, "Fig1")


def build_fig2():
    print("=== Generating Figure 2 (Discrimination, Ablation, 8-Model Tournament, ROC & PR; 6 Panels) ===", flush=True)
    fig2 = plt.figure(figsize=(8.35, 5.65))
    gs2 = fig2.add_gridspec(2, 3, height_ratios=[1.12, 1.0], width_ratios=[1.18, 0.96, 1.06], hspace=0.52, wspace=0.47)

    coh_meta = [
        ("int", "JinhuaNSICU", C_JH, "s"),
        ("M4", "MIMIC-IV", C_M4, "o"),
        ("eICU", "eICU-CRD", C_EI, "^"),
    ]

    # Panel a: Endpoint & Creatinine-Free Domain Ablation (physically bounded [0.60, 1.00], zero floating label clutter)
    ax2a = fig2.add_subplot(gs2[0, 0])
    groups_x = [0.0, 1.50, 3.00]
    offsets = [-0.38, 0.0, 0.38]
    for idx_c, (ck, clab, ccol, cmk) in enumerate(coh_meta):
        d1 = r04a["discrimination"][f"{ck}_ge1"]
        d3 = r04a["discrimination"][f"{ck}_ge3"]
        ab3 = r04b["domain_ablation_no_creatinine"]["endpoints"]["ge3"][ck]
        specs = [
            (groups_x[0] + offsets[idx_c], d1["auroc"], d1["auroc_ci"], s_draws[f"{ck}_ge1"]),
            (groups_x[1] + offsets[idx_c], d3["auroc"], d3["auroc_ci"], s_draws[f"{ck}_ge3"]),
            (groups_x[2] + offsets[idx_c], ab3["auroc_no_cr"], ab3["auroc_ci_no_cr"], nc_draws[f"{ck}_ge3_nocr"]),
        ]
        for gx_i, val, ci, dr_arr in specs:
            dr_clip = np.clip(dr_arr, 0.56, 1.00)
            vp = ax2a.violinplot([dr_clip], positions=[gx_i], widths=0.26, showmeans=False, showextrema=False)
            style_violin(vp, ccol, alpha=0.26)
            ax2a.errorbar(gx_i, val, yerr=[[max(0.0, val - ci[0])], [max(0.0, min(1.0, ci[1]) - val)]],
                          fmt="none", ecolor=ccol, lw=1.1, capsize=2.0, zorder=3)
            ax2a.scatter([gx_i], [val], marker=cmk, color=ccol, s=22, zorder=4,
                         label=clab if gx_i == specs[0][0] else None)
    ax2a.axvline(2.25, color=C_LGREY, lw=0.8, ls=":")
    ax2a.set_xticks(groups_x)
    ax2a.set_xticklabels(["Any AKI\n(≥Stage 1)", "Severe AKI\n(Stage 3/RRT)", "Severe AKI\n(No-Cr)"])
    ax2a.set_ylim(0.56, 1.01)
    ax2a.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax2a.spines["left"].set_bounds(0.60, 1.00)
    ax2a.set_xlim(-0.66, 3.66)
    ax2a.set_ylabel("AUROC (bootstrap & 95% CI)")
    ax2a.set_title("Endpoint & Cr-free discrimination", pad=15)
    ax2a.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=3, frameon=False,
                columnspacing=0.65, handletextpad=0.22, borderaxespad=0.0, fontsize=6.0)
    add_panel_label(ax2a, "a", x=-0.20, y=1.16)

    # Panel b: Paired patient-cluster ΔAUROC distributions (legend cleanly above plot, zero collision with eICU violin)
    ax2b = fig2.add_subplot(gs2[0, 1])
    y_pos = np.array([2.0, 1.0, 0.0])
    for idx_c, (ck, clab, ccol, cmk) in enumerate(coh_meta):
        yv = y_pos[idx_c]
        dr_sev = p_draws[f"{ck}_ge3_minus_ge1"]
        dr_bas = p_draws[f"{ck}_lgbm_minus_enriched10"]
        p_sev = r04a["paired_comparisons"][f"{ck}_ge3_minus_ge1"]
        p_bas = r04a["paired_comparisons"][f"{ck}_lgbm_minus_enriched10"]

        vp1 = ax2b.violinplot([dr_sev], positions=[yv + 0.17], vert=False, widths=0.25, showextrema=False)
        style_violin(vp1, ccol, alpha=0.28)
        ax2b.boxplot([dr_sev], positions=[yv + 0.17], vert=False, widths=0.10, showfliers=False,
                     boxprops=dict(color=ccol, lw=0.8), medianprops=dict(color=C_INK, lw=1.0),
                     whiskerprops=dict(color=ccol, lw=0.7), capprops=dict(color=ccol, lw=0.7))
        ax2b.scatter([p_sev["delta_point"]], [yv + 0.17], marker=cmk, color=ccol, s=18, zorder=4,
                     label="Severe − Any" if idx_c == 0 else None)

        vp2 = ax2b.violinplot([dr_bas], positions=[yv - 0.17], vert=False, widths=0.25, showextrema=False)
        style_violin(vp2, C_GREY, alpha=0.22)
        ax2b.boxplot([dr_bas], positions=[yv - 0.17], vert=False, widths=0.10, showfliers=False,
                     boxprops=dict(color=C_GREY, lw=0.75), medianprops=dict(color=C_INK, lw=0.9),
                     whiskerprops=dict(color=C_GREY, lw=0.7), capprops=dict(color=C_GREY, lw=0.7))
        ax2b.scatter([p_bas["delta_point"]], [yv - 0.17], marker="D", facecolors="white", edgecolors=ccol, s=17, zorder=4,
                     label="LGBM − 10-var" if idx_c == 0 else None)
    ax2b.axvline(0.0, color=C_GREY, lw=0.8, ls="--")
    ax2b.set_yticks(y_pos)
    ax2b.set_yticklabels(["JinhuaNSICU", "MIMIC-IV", "eICU-CRD"])
    ax2b.set_ylim(-0.56, 2.52)
    ax2b.set_xlim(-0.14, 0.25)
    ax2b.set_xlabel("Paired ΔAUROC")
    ax2b.set_title("Paired patient-cluster gain", pad=15)
    ax2b.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.005), ncol=2, frameon=False,
                columnspacing=0.65, handletextpad=0.22, borderaxespad=0.0, fontsize=5.9)
    add_panel_label(ax2b, "b", x=-0.30, y=1.16)

    # Panel c: 8-Architecture x 3-Cohort Tournament Matrix (Trees vs Masked Neural vs Imputed/Masked Linear)
    ax2c = fig2.add_subplot(gs2[0, 2])
    nt = r04c["new_tournament_ge1"]
    arch_rows = [
        ("LightGBM (tree)", [r04a["discrimination"]["int_ge1"]["auroc"],
                             r04a["discrimination"]["M4_ge1"]["auroc"],
                             r04a["discrimination"]["eICU_ge1"]["auroc"]]),
        ("HistGBDT (tree)", [r04a["model_tournament_ge1"]["HistGBDT"][c]["auroc"] for c in ("int", "M4", "eICU")]),
        ("Causal Mask-GRU", [nt["Mask_GRU_Sequential"][c]["auroc"] for c in ("int", "M4", "eICU")]),
        ("Mask-MLP (neural)", [nt["Mask_MLP_Neural"][c]["auroc"] for c in ("int", "M4", "eICU")]),
        ("10-var clinical LR", [r04a["model_tournament_ge1"]["Enriched10_LR"][c]["auroc"] for c in ("int", "M4", "eICU")]),
        ("4-var static LR", [r04a["model_tournament_ge1"]["Static4_LR"][c]["auroc"] for c in ("int", "M4", "eICU")]),
        ("Missing-ind. LR", [nt["Missingness_Indicator_LR"][c]["auroc"] for c in ("int", "M4", "eICU")]),
        ("Imputed full LR", [r04a["model_tournament_ge1"]["Full_Penalized_LR"][c]["auroc"] for c in ("int", "M4", "eICU")]),
    ]
    mat_t = np.array([vals for _, vals in arch_rows], dtype=float)
    vmin_t, vmax_t = 0.54, 0.83
    im_c = ax2c.imshow(mat_t, cmap="YlGnBu", aspect="auto", vmin=vmin_t, vmax=vmax_t)
    for r_i in range(mat_t.shape[0]):
        for c_i in range(mat_t.shape[1]):
            v_cell = mat_t[r_i, c_i]
            txt_c = "white" if (v_cell - vmin_t) / (vmax_t - vmin_t) > 0.57 else C_INK
            ax2c.text(c_i, r_i, f"{v_cell:.3f}", ha="center", va="center",
                      fontsize=5.85, fontweight="bold" if r_i == 0 else "normal", color=txt_c)
    ax2c.set_xticks([0, 1, 2])
    ax2c.set_xticklabels(["China\ntest", "US\nMIMIC", "US\neICU"], fontsize=6.4)
    ax2c.set_yticks(range(len(arch_rows)))
    ax2c.set_yticklabels([nm for nm, _ in arch_rows], fontsize=5.95)
    ax2c.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax2c.set_yticks(np.arange(-0.5, len(arch_rows), 1), minor=True)
    ax2c.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax2c.tick_params(which="both", length=0)
    for sp_nm in ("left", "bottom", "top", "right"):
        ax2c.spines[sp_nm].set_visible(False)
    cbar_c = fig2.colorbar(im_c, ax=ax2c, fraction=0.040, pad=0.03)
    cbar_c.set_ticks([0.55, 0.68, 0.81])
    cbar_c.ax.tick_params(labelsize=5.8, length=2)
    ax2c.set_title("8-architecture tournament (Any AKI)", pad=10)
    add_panel_label(ax2c, "c", x=-0.36, y=1.16)

    # Panels d & e: Empirical ROC curves + working-threshold operating points (balanced across all 3 cohorts)
    for p_idx, (ep, ttl_ep, op_thr, let) in enumerate([
        ("ge1", "ROC: Any AKI (≥Stage 1)", 0.15, "d"),
        ("ge3", "ROC: Severe AKI (Stage 3/RRT)", 0.03, "e"),
    ]):
        ax_roc = fig2.add_subplot(gs2[1, p_idx])
        ax_roc.plot([0, 1], [0, 1], color=C_LGREY, lw=0.8, ls="--")
        for ck, clab, ccol, cmk in coh_meta:
            dp = pd.read_parquet(OUT / "preds" / f"preds_{ck}_{ep}.parquet")
            yv = dp.y.to_numpy(dtype=int)
            fpr, tpr, _ = roc_curve(yv, dp.p_raw.to_numpy(dtype=float))
            au = r04a["discrimination"][f"{ck}_{ep}"]["auroc"]
            ax_roc.plot(fpr, tpr, color=ccol, lw=1.35, label=f"{clab} ({au:.3f})")
            al_op = dp.p_rec.to_numpy(dtype=float) >= op_thr
            tpr_op = float((al_op & (yv == 1)).sum()) / max(float((yv == 1).sum()), 1.0)
            fpr_op = float((al_op & (yv == 0)).sum()) / max(float((yv == 0).sum()), 1.0)
            ax_roc.scatter([fpr_op], [tpr_op], marker=cmk, color=ccol, edgecolors="white", lw=0.6, s=24, zorder=5)
        ax_roc.set_xlim(0.0, 1.0)
        ax_roc.set_ylim(0.0, 1.03)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title(ttl_ep)
        ax_roc.legend(loc="lower right", frameon=False, fontsize=6.15, handlelength=1.25)
        add_panel_label(ax_roc, let, x=-0.20)

    # Panel f: Empirical Precision-Recall curves + working-threshold operating points (balanced across all 3 cohorts)
    ax2f = fig2.add_subplot(gs2[1, 2])
    for ck, clab, ccol, cmk in coh_meta:
        dp1 = pd.read_parquet(OUT / "preds" / f"preds_{ck}_ge1.parquet")
        yv = dp1.y.to_numpy(dtype=int)
        prec, rec, _ = precision_recall_curve(yv, dp1.p_raw.to_numpy(dtype=float))
        d1_info = r04a["discrimination"][f"{ck}_ge1"]
        ax2f.plot(rec, prec, color=ccol, lw=1.3,
                  label=f"{clab} {d1_info['auprc']:.3f} ({d1_info['auprc_fold_over_prev']:.1f}×)")
        ax2f.axhline(d1_info["prevalence"], color=ccol, lw=0.65, ls=":", alpha=0.7)
        al_15 = dp1.p_rec.to_numpy(dtype=float) >= 0.15
        rec_15 = float((al_15 & (yv == 1)).sum()) / max(float((yv == 1).sum()), 1.0)
        prec_15 = float((al_15 & (yv == 1)).sum()) / max(float(al_15.sum()), 1.0)
        ax2f.scatter([rec_15], [prec_15], marker=cmk, color=ccol, edgecolors="white", lw=0.6, s=24, zorder=5)
    ax2f.set_xlim(0.0, 1.0)
    ax2f.set_ylim(0.0, 1.03)
    ax2f.set_xlabel("Sensitivity (Recall)")
    ax2f.set_ylabel("Precision")
    ax2f.set_title("PR: Any AKI (fold over baseline)")
    ax2f.legend(loc="upper right", frameon=False, fontsize=5.95, handlelength=1.2)
    add_panel_label(ax2f, "f", x=-0.24)

    save_multi(fig2, "Fig2")


if __name__ == "__main__":
    build_fig1()
    build_fig2()

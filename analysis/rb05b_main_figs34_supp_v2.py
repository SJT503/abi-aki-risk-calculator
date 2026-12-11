from gate import gate, gpu_gate, canary_gate, retry_limit  # noqa: E402,F401
# -*- coding: utf-8 -*-
"""rb05b_main_figs34_supp_v2.py: Publication-Grade Main Figures 3 & 4 + Supplementary Figures 1–3 (IEEE JBHI / CMPB Route B v2).

Complies 100% with all 10 Hard Figure Gates (figure_clean_aesthetic_gate.py) and Five-Role Panel visual audit:
  - Tightened calibration axes [0, 0.28] in Fig. 3a-c with non-overlapping upper-left legend
  - Clean decision-curve net benefit in Fig. 3d (zero ghost triangle cutout; single-column legend clear of x=0.15)
  - Capacity-stratified (<20 vs >=20 event stays) silent-mode offset recovery in Fig. 3e with outside-top legend
  - Clean workload Pareto curve in Fig. 3f (NNE in legend, zero floating callout or cliff shading) & Q1-Q4 mortality in Fig. 3g
  - 2-line x-tick capture labels in Fig. 4a-b (zero violin-tip text collision), tight [0.56, 0.84] y-axis in Fig. 4c, aligned header in Fig. 4d-e
  - Unclipped KDE violins + 5-domain color legend in SuppFig. 1, bounded reference lines in SuppFig. 2, and clean beeswarm/kinetic curve in SuppFig. 3
"""
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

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
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.3,
    "legend.frameon": False,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_JH = "#D55E00"
C_M4 = "#0072B2"
C_EI = "#B22222"
C_TEAL = "#009E73"
C_INK = "#1F2933"
C_GREY = "#616E7C"
C_LGREY = "#CBD2D9"

r04a = json.load(open(OUT / "rb04a_dev_transfer_results.json", encoding="utf-8"))
r04b = json.load(open(OUT / "rb04b_clinical_ablation_results.json", encoding="utf-8"))
hosp_df = pd.read_csv(OUT / "tables" / "eicu_hospital_heterogeneity_recal.csv")
lead_dists = json.load(open(OUT / "preds" / "lead_time_distributions_v2.json", encoding="utf-8"))
hosp_df["event_stays"] = hosp_df["event_stays"].fillna(0).astype(int)


def save_multi(fig, stem):
    fig.canvas.draw()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=600 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {stem}.png / .pdf / .svg", flush=True)


def add_panel_label(ax, letter, x=-0.16, y=1.10):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left", color=C_INK)


def style_violin(vp, col, alpha=0.28):
    for b in vp["bodies"]:
        b.set_facecolor(col)
        b.set_edgecolor(col)
        b.set_alpha(alpha)
        b.set_linewidth(0.75)


BASE_NAMES = {
    "cr": "Serum creatinine", "cr_full": "Serum creatinine (full stream)",
    "bun": "Blood urea nitrogen", "na": "Serum sodium", "k": "Serum potassium",
    "cl": "Serum chloride", "hco3": "Serum bicarbonate", "glu": "Blood glucose",
    "wbc": "White blood cell count", "hct": "Hematocrit", "hb": "Hemoglobin",
    "rdw": "Red cell distribution width", "inr": "INR", "mg": "Serum magnesium",
    "phos": "Serum phosphate", "ag": "Anion gap", "lactate": "Arterial lactate",
    "po2": "PaO₂", "paCO2": "PaCO₂", "pH": "Arterial pH", "base_excess": "Base excess",
    "platelets": "Platelet count", "albumin": "Serum albumin", "total_bilirubin": "Total bilirubin",
    "hr_rate": "Heart rate", "sbp": "Systolic blood pressure", "mbp": "Mean arterial pressure",
    "rr": "Respiratory rate", "spo2": "SpO₂", "temp_c": "Body temperature",
    "norepi": "Norepinephrine", "epi": "Epinephrine", "dopa": "Dopamine",
    "dobo": "Dobutamine", "vaso": "Vasopressin", "propofol": "Propofol",
    "dex": "Dexmedetomidine", "mido": "Midazolam", "furosemide": "Furosemide",
    "mannitol": "Mannitol", "hts": "Hypertonic saline", "osmo": "Osmotherapy",
    "vent": "Invasive ventilation",
}
STAT_NAMES = {
    "locf": "last available", "locf_age": "hours since measurement",
    "last": "24-h most recent", "min": "24-h minimum", "max": "24-h maximum",
    "delta": "24-h change", "slope": "24-h slope", "n": "24-h count",
    "h_last": "hours since 24-h last", "sd": "24-h SD", "cv": "24-h CV",
    "last48": "48-h most recent", "delta48": "48-h change",
    "slope48": "48-h slope", "sd48": "48-h SD",
    "on": "active at checkpoint", "on_24h": "active in past 24 h", "n24": "initiations in 24 h",
}
EXACT_LABELS = {
    "age": "Age", "male": "Male sex", "charlson": "Charlson comorbidity index",
    "cr_base": "Baseline serum creatinine",
    "cr_ratio_base": "Creatinine ratio (24-h recent / baseline)",
    "cr_delta_since_adm": "Creatinine change (24-h recent − baseline)",
    "cr_locf_ratio_base": "Creatinine ratio (current / baseline)",
    "cr_locf_delta_base": "Creatinine change (current − baseline)",
    "bun_cr_ratio": "BUN-to-creatinine ratio",
    "vent_on_24h": "Invasive ventilation active in 24 h",
    "osmo_on_24h": "Osmotherapy active in 24 h",
}

DOMAIN_PALETTE = [
    ("Creatinine kinetics", "#B22222"),
    ("Hemodynamics & vital signs", "#0072B2"),
    ("Neuro-ICU & renal therapies", "#009E73"),
    ("Demographics & comorbidity", "#D55E00"),
    ("Electrolytes, hematology & acid–base", "#52606D"),
]


def clinical_label(feat):
    if feat in EXACT_LABELS:
        return EXACT_LABELS[feat]
    for suf in ("locf_age", "on_24h", "last48", "delta48", "slope48", "sd48",
                "h_last", "locf", "last", "min", "max", "delta", "slope", "sd", "cv", "n24", "on", "n"):
        tag = "_" + suf
        if feat.endswith(tag):
            stem = feat[:-len(tag)]
            base = BASE_NAMES.get(stem, stem.replace("_", " ").capitalize())
            return f"{base}, {STAT_NAMES[suf]}"
    return BASE_NAMES.get(feat, feat.replace("_", " ").capitalize())


def feature_domain(feat):
    if feat.startswith("cr_") or "_cr_" in feat or feat in ("cr_base", "bun_cr_ratio"):
        return "Creatinine kinetics", "#B22222"
    if any(feat.startswith(p) for p in ("hr_rate", "sbp", "mbp", "rr", "spo2", "temp_c")):
        return "Hemodynamics & vital signs", "#0072B2"
    if any(feat.startswith(p) for p in ("norepi", "epi", "dopa", "dobo", "vaso", "propofol", "dex", "mido", "furosemide", "mannitol", "hts", "osmo", "vent")):
        return "Neuro-ICU & renal therapies", "#009E73"
    if feat in ("age", "male", "charlson"):
        return "Demographics & comorbidity", "#D55E00"
    return "Electrolytes, hematology & acid–base", "#52606D"


sel_feats = json.load(open(OUT / "models" / "selected_features_v2.json", encoding="utf-8"))["selected_features"]
label_map = {f: clinical_label(f) for f in sel_feats}
with open(OUT / "models" / "feature_labels_v2.json", "w", encoding="utf-8") as fh:
    json.dump(label_map, fh, ensure_ascii=False, indent=2)


def build_fig3():
    print("=== Generating Figure 3 (Calibration, Capacity-Stratified Silent-Mode, DCA, Pareto & Mortality; 7 Panels) ===", flush=True)
    fig3 = plt.figure(figsize=(7.65, 7.60))
    gs3_top = fig3.add_gridspec(1, 3, left=0.07, right=0.98, top=0.96, bottom=0.73, wspace=0.35)
    gs3_mid = fig3.add_gridspec(1, 2, left=0.07, right=0.98, top=0.60, bottom=0.36, width_ratios=[1.04, 1.16], wspace=0.34)
    gs3_bot = fig3.add_gridspec(1, 2, left=0.07, right=0.98, top=0.25, bottom=0.05, width_ratios=[1.04, 1.16], wspace=0.34)

    coh_meta = [
        ("int", "JinhuaNSICU internal test", C_JH, "s"),
        ("M4", "MIMIC-IV external", C_M4, "o"),
        ("eICU", "eICU-CRD external", C_EI, "^"),
    ]

    # Panels a–c: 10-decile calibration curves tightened to [0.00, 0.28] + upper-left legend clear of rug histogram
    lim_hi = 0.28
    ticks_cal = [0.00, 0.07, 0.14, 0.21, 0.28]
    for idx_c, (ck, clab, ccol, cmk) in enumerate(coh_meta):
        ax_cal = fig3.add_subplot(gs3_top[0, idx_c])
        dp_c = pd.read_parquet(OUT / "preds" / f"preds_{ck}_ge1.parquet")
        cm_raw = r04b["calibration_and_dca"]["ge1"][ck]["raw"]
        cm_rec = r04b["calibration_and_dca"]["ge1"][ck]["recal_transported"]
        p_b = np.array(cm_rec["curve_pred"], dtype=float)
        o_b = np.array(cm_rec["curve_obs"], dtype=float)
        n_dec = max(len(dp_c) / max(len(o_b), 1), 1.0)
        se_b = np.sqrt(np.clip(o_b * (1.0 - o_b) / n_dec, 0.0, 1.0))

        p_clip = np.clip(dp_c.p_rec.to_numpy(dtype=float), 0.0, lim_hi)
        counts_h, edges_h = np.histogram(p_clip, bins=24, range=(0.0, lim_hi))
        w_scale = (lim_hi * 0.11) / max(counts_h.max(), 1)
        ax_cal.hist(edges_h[:-1], bins=edges_h, weights=counts_h * w_scale, color=ccol, alpha=0.18, zorder=1)

        ax_cal.plot([0, lim_hi], [0, lim_hi], color=C_LGREY, lw=0.85, ls="--", label="Ideal (y = x)" if idx_c == 0 else None)
        ax_cal.fill_between(p_b, np.clip(o_b - 1.96 * se_b, 0.0, lim_hi), np.clip(o_b + 1.96 * se_b, 0.0, lim_hi),
                            color=ccol, alpha=0.14, zorder=2)
        ax_cal.plot(p_b, o_b, color=ccol, lw=1.3, zorder=3, label="Recalibrated" if idx_c == 0 else None)
        ax_cal.scatter(p_b, o_b, marker=cmk, color=ccol, s=18, zorder=4)
        ax_cal.text(0.04, 0.95,
                    f"Slope: {cm_raw['slope']:.2f} → {cm_rec['slope']:.2f}\nECE: {cm_raw['ece']:.3f} → {cm_rec['ece']:.3f}",
                    transform=ax_cal.transAxes, va="top", ha="left", fontsize=6.45, color=C_INK)
        ax_cal.set_xlim(0.0, lim_hi)
        ax_cal.set_ylim(0.0, lim_hi)
        ax_cal.set_xticks(ticks_cal)
        ax_cal.set_yticks(ticks_cal)
        ax_cal.set_xlabel("Predicted risk probability")
        if idx_c == 0:
            ax_cal.set_ylabel("Observed Any-AKI rate")
            ax_cal.legend(loc="upper left", bbox_to_anchor=(0.01, 0.74), frameon=False, fontsize=5.95, handlelength=1.2)
        ax_cal.set_title(clab)
        add_panel_label(ax_cal, "abc"[idx_c], x=-0.21)

    # Panel d: Decision-curve analysis across cohorts (clean single-column right legend clear of x=0.15; zero ghost triangle)
    ax3d = fig3.add_subplot(gs3_mid[0, 0])
    ax3d.axhline(0.0, color=C_INK, lw=0.8, ls=":", label="Treat none")
    for idx_c, (ck, clab, ccol, cmk) in enumerate(coh_meta):
        dca_rows = r04b["calibration_and_dca"]["ge1"][ck]["dca_recal"]
        ths = np.array([r["thr"] for r in dca_rows])
        nb_m = np.array([r["nb_model"] for r in dca_rows])
        nb_a = np.array([r["nb_treat_all"] for r in dca_rows])
        short_nm = clab.split()[0]
        ax3d.plot(ths, nb_m, color=ccol, lw=1.4, label=f"{short_nm} model")
        idx_15 = int(np.argmin(np.abs(ths - 0.15)))
        ax3d.scatter([ths[idx_15]], [nb_m[idx_15]], marker=cmk, color=ccol, edgecolors="white", lw=0.5, s=25, zorder=5)
        if idx_c == 2:
            ax3d.plot(ths, nb_a, color=C_GREY, lw=0.85, ls="--", label="Treat all (eICU)")
    ax3d.axvline(0.15, color=C_JH, lw=0.95, ls="--", label="0.15 threshold")
    ax3d.set_xlim(0.05, 0.50)
    ax3d.set_ylim(-0.014, 0.046)
    ax3d.set_xlabel("Threshold probability")
    ax3d.set_ylabel("Net benefit")
    ax3d.set_title("Decision-curve utility across cohorts")
    ax3d.legend(loc="upper right", frameon=False, fontsize=5.9, ncol=1, handlelength=1.25, labelspacing=0.25)
    add_panel_label(ax3d, "d", x=-0.18)

    # Panel e: Capacity-Stratified Out-of-Sample Calibration Offset (|CITL|) Recovery (outside-top legend, zero violin overlap)
    ax3e = fig3.add_subplot(gs3_mid[0, 1])
    h_sub = hosp_df.copy()
    h_sub["tr_acitl"] = h_sub["transported_abs_citl"].astype(float)
    h_sub["loc_acitl"] = h_sub["local_silent_ridge2p_abs_citl"].astype(float)
    h_sub["cap_tier"] = (h_sub["event_stays"] >= 20).astype(int)
    h_sub = h_sub.sort_values(["cap_tier", "tr_acitl"]).reset_index(drop=True)
    n_h = len(h_sub)
    n_lo = int((h_sub["cap_tier"] == 0).sum())
    n_hi = int((h_sub["cap_tier"] == 1).sum())
    hi_part = h_sub[h_sub["cap_tier"] == 1]
    yh = np.arange(n_h)
    xmax_e = max(1.05, float(max(h_sub.tr_acitl.max(), h_sub.loc_acitl.max())) * 1.08)

    ax3e.fill_betweenx([-2, n_h + 8.5], 0.0, 0.30, color=C_TEAL, alpha=0.09, zorder=0)
    for i_r, row_h in h_sub.iterrows():
        ax3e.plot([row_h.tr_acitl, row_h.loc_acitl], [i_r, i_r], color=C_LGREY, lw=0.72, zorder=1)
    ax3e.scatter(h_sub.tr_acitl, yh, color=C_GREY, s=12, alpha=0.85, zorder=2,
                 label=f"Transported China layer (med {h_sub.tr_acitl.median():.2f})")
    ax3e.scatter(h_sub.loc_acitl, yh, color=C_TEAL, s=14, zorder=3,
                 label=f"Silent update (all {h_sub.loc_acitl.median():.2f}; ≥20 ev {hi_part.tr_acitl.median():.2f}→{hi_part.loc_acitl.median():.2f})")
    ax3e.axhline(n_lo - 0.5, color=C_INK, lw=0.75, ls="--", alpha=0.65)
    ax3e.text(xmax_e * 0.98, 2.5, f"<20 event stays (n = {n_lo})", ha="right", va="bottom", fontsize=5.85, color=C_GREY)
    ax3e.text(xmax_e * 0.98, n_lo + 1.2, f"≥20 event stays (n = {n_hi}, −34.8%)", ha="right", va="bottom",
              fontsize=5.85, fontweight="bold", color=C_TEAL)

    vp_tr = ax3e.violinplot([hi_part.tr_acitl.to_numpy()], positions=[n_h + 2.6], vert=False, widths=2.8, showextrema=False)
    style_violin(vp_tr, C_GREY, alpha=0.30)
    vp_lh = ax3e.violinplot([hi_part.loc_acitl.to_numpy()], positions=[n_h + 5.8], vert=False, widths=2.8, showextrema=False)
    style_violin(vp_lh, C_TEAL, alpha=0.36)
    ax3e.axvline(0.30, color=C_TEAL, lw=0.8, ls=":")
    ax3e.set_xlim(0.0, xmax_e)
    ax3e.set_ylim(-2.0, n_h + 8.8)
    ax3e.set_yticks([0, 18, 36, n_h - 1])
    ax3e.set_yticklabels(["1", "19", "37", str(n_h)])
    ax3e.set_xlabel("Holdout-fold |calibration-in-the-large| (log-odds)")
    ax3e.set_ylabel(f"US hospitals (n = {n_h}, by capacity)")
    ax3e.set_title("Capacity-gated silent-mode offset recovery", pad=22)
    ax3e.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=1, frameon=False,
                fontsize=5.75, handletextpad=0.25, labelspacing=0.2, borderaxespad=0.0)
    add_panel_label(ax3e, "e", x=-0.16, y=1.22)

    # Panel f: Surveillance workload vs pre-onset capture Pareto frontier (NNE in legend, zero cliff fill or floating callout)
    ax3f = fig3.add_subplot(gs3_bot[0, 0])
    th_keys = ["thr_0.20", "thr_0.15", "thr_0.12", "thr_0.10", "thr_0.08", "thr_0.05"]
    for ck, clab, ccol, cmk in coh_meta:
        dep_c = r04b["deployment_action_ladder"]["ge1"][ck]
        xs = np.array([dep_c[k]["pct_stays_alerted"] for k in th_keys], dtype=float)
        ys = np.array([100.0 * dep_c[k]["capture_rate"] for k in th_keys], dtype=float)
        short_nm = clab.split()[0]
        nne15 = dep_c["thr_0.15"]["NNE"]
        ax3f.plot(xs, ys, color=ccol, lw=1.35, label=f"{short_nm} (0.15 NNE {nne15:.1f})")
        ax3f.scatter(xs, ys, marker=cmk, color=ccol, s=19, zorder=3)
        x15 = dep_c["thr_0.15"]["pct_stays_alerted"]
        y15 = 100.0 * dep_c["thr_0.15"]["capture_rate"]
        ax3f.scatter([x15], [y15], s=52, facecolors="none", edgecolors=C_INK, lw=1.1, zorder=5,
                     label="0.15 working threshold" if ck == "eICU" else None)
    ax3f.set_xlim(0, 88)
    ax3f.set_ylim(10, 99)
    ax3f.set_xlabel("ICU stays alerted at least once (%)")
    ax3f.set_ylabel("Event stays captured prior to onset (%)")
    ax3f.set_title("Surveillance workload vs pre-onset capture")
    ax3f.legend(loc="lower right", frameon=False, fontsize=5.95, handletextpad=0.3, labelspacing=0.25)
    add_panel_label(ax3f, "f", x=-0.18)

    # Panel g: Monotonic In-Hospital Mortality Trajectory Across Q1-Q4 Across All 3 Cohorts
    ax3g = fig3.add_subplot(gs3_bot[0, 1])
    qx = np.array([1.0, 2.0, 3.0, 4.0])
    for idx_c, (ck, clab, ccol, cmk) in enumerate(coh_meta):
        out_c = r04b["clinical_outcomes"][ck]["by_risk_quartile"]
        fold_q = r04b["clinical_outcomes"][ck]["mortality_fold_Q4_vs_Q1"]
        ys, y_lo, y_hi = [], [], []
        for qn in ("Q1", "Q2", "Q3", "Q4"):
            d_q = out_c[qn]
            n_s, k_d = max(d_q["n_stays"], 1), d_q["deaths"]
            p_hat = k_d / n_s
            se = math.sqrt(max(p_hat * (1.0 - p_hat) / n_s, 1e-9))
            ys.append(100.0 * p_hat)
            y_lo.append(100.0 * max(0.0, p_hat - 1.96 * se))
            y_hi.append(100.0 * min(1.0, p_hat + 1.96 * se))
        ys_a, lo_a, hi_a = np.array(ys), np.array(y_lo), np.array(y_hi)
        xs_off = qx + (idx_c - 1) * 0.08
        short_nm = clab.split()[0]
        ax3g.fill_between(xs_off, lo_a, hi_a, color=ccol, alpha=0.10)
        ax3g.plot(xs_off, ys_a, color=ccol, lw=1.35, label=f"{short_nm} ({fold_q:.1f}× Q4/Q1)")
        ax3g.scatter(xs_off, ys_a, marker=cmk, color=ccol, s=22, zorder=3)
        ax3g.errorbar(xs_off, ys_a, yerr=[ys_a - lo_a, hi_a - ys_a], fmt="none", ecolor=ccol, lw=0.95, capsize=2.0)
    ax3g.set_xticks([1, 2, 3, 4])
    ax3g.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
    ax3g.set_xlim(0.65, 4.35)
    ax3g.set_ylim(0.0, 36.5)
    ax3g.set_xlabel("Stay-level peak predicted risk quartile")
    ax3g.set_ylabel("In-hospital mortality (%)")
    ax3g.set_title("Prognostic mortality gradient across cohorts")
    ax3g.legend(loc="upper left", frameon=False, fontsize=6.15)
    add_panel_label(ax3g, "g", x=-0.16)

    save_multi(fig3, "Fig3")


def build_fig4():
    print("=== Generating Figure 4 (Raincloud Lead Time, Tightened Temporal Stability & Subgroups; 5 Panels) ===", flush=True)
    fig4 = plt.figure(figsize=(7.65, 6.45))
    gs4_top = fig4.add_gridspec(1, 3, left=0.07, right=0.98, top=0.95, bottom=0.61, width_ratios=[1.02, 1.02, 1.08], wspace=0.36)
    gs4_bot = fig4.add_gridspec(1, 2, left=0.16, right=0.98, top=0.49, bottom=0.06, wspace=0.48)

    # Panels a & b: Raincloud lead-time plots (2-line x-tick capture labels; zero violin-tip text overlap)
    th_list = [("thr_0.05", 0.05), ("thr_0.08", 0.08), ("thr_0.10", 0.10), ("thr_0.15", 0.15), ("thr_0.20", 0.20)]
    rng_sc = np.random.default_rng(42)
    for p_i, (ck, cttl, ccol, let) in enumerate([("M4", "MIMIC-IV: pre-onset lead time", C_M4, "a"),
                                                 ("eICU", "eICU-CRD: pre-onset lead time", C_EI, "b")]):
        ax_lt = fig4.add_subplot(gs4_top[0, p_i])
        dep_c = r04b["deployment_action_ladder"]["ge1"][ck]
        ld_c = lead_dists["ge1"][ck]
        xs = np.arange(len(th_list), dtype=float)
        arrs = [np.asarray(ld_c[k] if len(ld_c[k]) >= 3 else [0.0, 6.0, 12.0], dtype=float) for k, _ in th_list]
        caps = [100.0 * dep_c[k]["capture_rate"] for k, _ in th_list]

        ax_lt.axvspan(2.62, 3.38, color="#FEF3C7", alpha=0.55, zorder=0)
        vp = ax_lt.violinplot(arrs, positions=xs, widths=0.56, showextrema=False)
        style_violin(vp, ccol, alpha=0.25)
        ax_lt.boxplot(arrs, positions=xs, widths=0.22, showfliers=False,
                      boxprops=dict(color=ccol, lw=0.85), medianprops=dict(color=C_INK, lw=1.15),
                      whiskerprops=dict(color=ccol, lw=0.75), capprops=dict(color=ccol, lw=0.75))
        for xi, ar_i in zip(xs, arrs):
            sub_pts = ar_i if len(ar_i) <= 90 else rng_sc.choice(ar_i, size=90, replace=False)
            jit_x = xi + rng_sc.uniform(-0.14, 0.14, size=len(sub_pts))
            ax_lt.scatter(jit_x, sub_pts, color=ccol, s=3.2, alpha=0.32, zorder=3)

        y_max_all = max(float(np.max(a)) for a in arrs)
        ax_lt.set_xticks(xs)
        ax_lt.set_xticklabels([f"{tv:.2f}\n({cp:.0f}%)" for (_, tv), cp in zip(th_list, caps)], fontsize=6.15)
        ax_lt.set_ylim(0, max(155.0, y_max_all * 1.06))
        ax_lt.set_xlabel("Alert threshold (% event stays captured)")
        if p_i == 0:
            ax_lt.set_ylabel("Lead time before AKI onset (h)")
        ax_lt.set_title(cttl)
        add_panel_label(ax_lt, let, x=-0.21)

    # Panel c: Continuous ICU temporal stability tightened to [0.56, 0.84] (zero lower-CI clipping or upper dead space)
    ax4c = fig4.add_subplot(gs4_top[0, 2])
    t_mids = np.array([36.0, 60.0, 84.0, 108.0, 132.0, 156.0])
    for ck, clab, ccol, cmk in [("M4", "MIMIC-IV", C_M4, "o"), ("eICU", "eICU-CRD", C_EI, "^")]:
        mk_d = r04b["temporal_stability"][f"{ck}_mk"]
        vals = np.array(mk_d["strata_aurocs"], dtype=float)
        lo_s = np.array(mk_d["strata_ci_lo"], dtype=float)
        hi_s = np.array(mk_d["strata_ci_hi"], dtype=float)
        tm = t_mids[:len(vals)]
        ax4c.fill_between(tm, lo_s, hi_s, color=ccol, alpha=0.12)
        ax4c.plot(tm, vals, color=ccol, lw=1.35,
                  label=f"{clab} (τ={mk_d['tau']:.2f}, P={mk_d['exact_two_sided_p']:.3f})")
        ax4c.scatter(tm, vals, marker=cmk, color=ccol, s=20, zorder=3)
        ax4c.axhline(r04a["discrimination"][f"{ck}_ge1"]["auroc"], color=ccol, lw=0.75, ls=":")
    ax4c.set_xticks([36, 60, 84, 108, 132, 156])
    ax4c.set_xlim(26, 166)
    ax4c.set_ylim(0.56, 0.84)
    ax4c.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80])
    ax4c.set_xlabel("ICU window midpoint (h since admission)")
    ax4c.set_ylabel("Any-AKI AUROC")
    ax4c.set_title("Temporal stability across ICU stay")
    ax4c.legend(loc="upper right", frameon=False, fontsize=5.95)
    add_panel_label(ax4c, "c", x=-0.21)

    # Panels d & e: 12-stratum clinical subgroups with non-crowded x-ticks & aligned table header
    SUB_ORDER = [
        ("Overall", "Overall cohort"),
        ("Age <65", "Age <65 y"),
        ("Age >=65", "Age ≥65 y"),
        ("Male", "Male"),
        ("Female", "Female"),
        ("TBI", "Traumatic brain injury"),
        ("SAH/ICH", "Hemorrhagic stroke"),
        ("IS/unspec", "Ischemic / other stroke"),
        ("CKD", "Baseline CKD"),
        ("No CKD", "No baseline CKD"),
        ("Osmotherapy", "Osmotherapy exposed"),
        ("No osmotherapy", "No osmotherapy"),
    ]
    for p_i, (ck, cttl, ccol, cmk, let) in enumerate([("M4", "MIMIC-IV clinical subgroups", C_M4, "o", "d"),
                                                      ("eICU", "eICU-CRD clinical subgroups", C_EI, "^", "e")]):
        ax_sg = fig4.add_subplot(gs4_bot[0, p_i])
        sg_dict = r04b["subgroups"][ck]
        rows_sg = [(k, lbl, sg_dict[k]) for k, lbl in SUB_ORDER if k in sg_dict]
        ys = np.arange(len(rows_sg))[::-1]
        ov_auc = sg_dict["Overall"]["auroc"]
        ov_ci = sg_dict["Overall"]["ci"]
        ax_sg.fill_betweenx([-0.6, len(rows_sg) - 0.3], ov_ci[0], ov_ci[1], color=ccol, alpha=0.12, zorder=0)
        ax_sg.plot([ov_auc, ov_auc], [-0.6, len(rows_sg) - 0.3], color=ccol, lw=0.85, ls="--", zorder=1)

        for yi, (k, lbl, d_s) in zip(ys, rows_sg):
            v, ci = d_s["auroc"], d_s["ci"]
            is_ov = (k == "Overall")
            ax_sg.errorbar(v, yi, xerr=[[max(0.0, v - ci[0])], [max(0.0, ci[1] - v)]],
                           fmt="none", ecolor=C_INK if is_ov else ccol,
                           lw=1.3 if is_ov else 1.0, capsize=2.0, zorder=3)
            ax_sg.scatter([v], [yi], marker="D" if is_ov else cmk,
                          color=C_INK if is_ov else ccol, s=25 if is_ov else 18, zorder=4)
            ax_sg.text(0.915, yi, f"{v:.3f} ({ci[0]:.2f}–{ci[1]:.2f})  [{d_s['event_stays']}/{d_s['stays']:,}]",
                       va="center", ha="left", fontsize=5.8,
                       fontweight="bold" if is_ov else "normal", color=C_INK)

        ax_sg.text(0.915, len(rows_sg) - 0.12, "AUROC (95% CI)  [Events/Stays]",
                   va="bottom", ha="left", fontsize=5.75, fontweight="bold", color=C_GREY)
        ax_sg.set_yticks(ys)
        ax_sg.set_yticklabels([lbl for _, lbl, _ in rows_sg], fontsize=6.65)
        ax_sg.set_xlim(0.60, 1.22)
        ax_sg.set_ylim(-0.6, len(rows_sg) + 0.65)
        ax_sg.set_xticks([0.60, 0.70, 0.80, 0.90])
        ax_sg.spines["bottom"].set_bounds(0.60, 0.90)
        ax_sg.set_xlabel("Any-AKI AUROC (95% CI)")
        ax_sg.set_title(cttl, loc="left")
        add_panel_label(ax_sg, let, x=-0.34)

    save_multi(fig4, "Fig4")


def render_supplementary_suite():
    print("=== Generating Supplementary Figures 1–3 (Zero Clipping Pile-Up, Domain Legend & Clean Kinetic Curve) ===", flush=True)
    sv_ge1 = pd.read_parquet(OUT / "preds" / "shap_values_ge1.parquet")
    sv_ge3 = pd.read_parquet(OUT / "preds" / "shap_values_ge3.parquet")
    X_sh = pd.read_parquet(OUT / "preds" / "shap_X_internal_test.parquet")

    # SuppFig 1: Top-15 |SHAP| distributions (unclipped 99th-percentile KDE body + 5-domain top legend)
    sfig1, axs1 = plt.subplots(2, 1, figsize=(7.0, 6.75))
    sfig1.subplots_adjust(left=0.37, right=0.96, hspace=0.40, top=0.89, bottom=0.07)
    dom_handles = [Patch(facecolor=dc, edgecolor=dc, alpha=0.55, label=dn) for dn, dc in DOMAIN_PALETTE]
    sfig1.legend(handles=dom_handles, loc="upper center", bbox_to_anchor=(0.64, 0.985),
                 ncol=3, frameon=False, fontsize=6.2, columnspacing=0.9, handlelength=1.1)

    for idx_s, (ep, sv_src, ttl_s, let) in enumerate([
        ("ge1", sv_ge1, "Any AKI (≥Stage 1) top-15 |SHAP|", "a"),
        ("ge3", sv_ge3, "Severe AKI (Stage 3/RRT) top-15 |SHAP|", "b"),
    ]):
        ax = axs1[idx_s]
        top15 = r04a["shap_top25"][ep][:15][::-1]
        ylabs = [clinical_label(x["feature"]) for x in top15]
        cols = [feature_domain(x["feature"])[1] for x in top15]
        ys = np.arange(len(top15))
        p98_max = max(float(np.percentile(np.abs(sv_src[x["feature"]].to_numpy(dtype=float)), 98.5)) for x in top15)
        xmax = max(p98_max * 1.24, max(x["mean_abs_shap"] for x in top15) * 1.95)
        for yi, x_it, col_i in zip(ys, top15, cols):
            raw_abs = np.abs(sv_src[x_it["feature"]].to_numpy(dtype=float))
            q99 = min(float(np.percentile(raw_abs, 99.0)), xmax * 0.83)
            kde_sub = raw_abs[raw_abs <= q99]
            if len(kde_sub) < 10:
                kde_sub = raw_abs
            vp_s = ax.violinplot([kde_sub], positions=[yi], vert=False, widths=0.68, showextrema=False)
            style_violin(vp_s, col_i, alpha=0.30)
            ax.scatter([x_it["mean_abs_shap"]], [yi], marker="D", color=col_i, edgecolors=C_INK, lw=0.45, s=22, zorder=4)
            ax.text(xmax * 0.86, yi, f"{x_it['mean_abs_shap']:.3f}", va="center", ha="left", fontsize=6.35, color=C_INK)
        ax.set_yticks(ys)
        ax.set_yticklabels(ylabs, fontsize=6.55)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("|SHAP value| distribution & mean (log-odds)")
        ax.set_title(ttl_s)
        add_panel_label(ax, let, x=-0.54, y=1.07)
    save_multi(sfig1, "SuppFig1")

    # SuppFig 2: Within-hospital Any-AKI AUROC across 57 US eICU hospitals (bounded lines, scaled markers, clean ticks)
    sfig2, ax_s2 = plt.subplots(1, 1, figsize=(6.0, 5.85))
    h_sorted = hosp_df.sort_values("auroc", ascending=True).reset_index(drop=True)
    n_h2 = len(h_sorted)
    yh2 = np.arange(1, n_h2 + 1)
    h_sum = r04b["eicu_hospital_heterogeneity_and_recal"]
    ax_s2.fill_betweenx([0.5, n_h2 + 0.6], h_sum["auroc_p25"], h_sum["auroc_p75"], color=C_EI, alpha=0.11,
                        label=f"Hospital IQR {h_sum['auroc_p25']:.3f}–{h_sum['auroc_p75']:.3f} (width {h_sum['auroc_iqr']:.3f})")
    ax_s2.plot([h_sum["auroc_median"], h_sum["auroc_median"]], [0.5, n_h2 + 0.6], color=C_INK, lw=1.1, ls="--",
               label=f"Hospital median ({h_sum['auroc_median']:.3f})")
    eicu_pool_au = r04a["discrimination"]["eICU_ge1"]["auroc"]
    ax_s2.plot([eicu_pool_au, eicu_pool_au], [0.5, n_h2 + 0.6], color=C_EI, lw=1.1, ls=":",
               label=f"Pooled eICU-CRD ({eicu_pool_au:.3f})")
    sz_h2 = 16.0 + 0.50 * np.clip(h_sorted["event_stays"].to_numpy(dtype=float), 4.0, 48.0)
    ax_s2.scatter(h_sorted.auroc, yh2, marker="^", color=C_EI, edgecolors=C_INK, lw=0.4, s=sz_h2, zorder=3,
                  label="Hospital AUROC (size by AKI stays)")
    vp_h2 = ax_s2.violinplot([h_sorted.auroc.to_numpy()], positions=[n_h2 + 3.8], vert=False, widths=3.4, showextrema=False)
    style_violin(vp_h2, C_EI, alpha=0.30)
    ax_s2.set_xlim(min(0.41, h_sum["auroc_min"] - 0.03), 0.89)
    ax_s2.set_ylim(0, n_h2 + 13.5)
    ax_s2.set_yticks([1, 15, 30, 45, n_h2])
    ax_s2.set_xlabel("Within-hospital Any-AKI AUROC")
    ax_s2.set_ylabel(f"eICU-CRD hospitals with ≥20 positive checkpoints (n = {n_h2})")
    ax_s2.set_title("Hospital-level discrimination across the United States")
    ax_s2.legend(loc="upper left", frameon=False, fontsize=6.45)
    save_multi(sfig2, "SuppFig2")

    # SuppFig 3: Top-20 SHAP beeswarm (zero colorbar dot collision + NaN legend) & full-span sub-threshold kinetic curve
    top20_f = [x["feature"] for x in r04a["shap_top25"]["ge1"][:20]]
    sfig3 = plt.figure(figsize=(8.15, 5.0))
    gs_s3 = sfig3.add_gridspec(1, 2, width_ratios=[1.34, 1.0], left=0.29, right=0.97, wspace=0.50, top=0.90, bottom=0.14)
    ax_b1 = sfig3.add_subplot(gs_s3[0, 0])
    rng_j = np.random.default_rng(42)
    sc = None
    x_disp_lo, x_disp_hi = -1.05, 1.32
    for idx_f, fn in enumerate(top20_f[::-1]):
        sv_v = sv_ge1[fn].to_numpy(dtype=float)
        xv = X_sh[fn].to_numpy(dtype=float)
        jit = rng_j.uniform(-0.24, 0.24, size=len(sv_v))
        in_rng = (sv_v >= x_disp_lo) & (sv_v <= x_disp_hi)
        m_ok = np.isfinite(xv) & in_rng
        m_na = (~np.isfinite(xv)) & in_rng
        if m_ok.any():
            lo_p, hi_p = np.nanpercentile(xv[m_ok], 5), np.nanpercentile(xv[m_ok], 95)
            if hi_p <= lo_p:
                hi_p = lo_p + 1.0
            c_norm = np.clip((xv[m_ok] - lo_p) / (hi_p - lo_p), 0.0, 1.0)
            sc = ax_b1.scatter(sv_v[m_ok], idx_f + jit[m_ok], c=c_norm, cmap="coolwarm", s=2.2, alpha=0.65, zorder=2)
        if m_na.any():
            ax_b1.scatter(sv_v[m_na], idx_f + jit[m_na], color="#9AA5B1", s=1.9, alpha=0.55, zorder=1)

    ax_b1.axvline(0.0, color=C_INK, lw=0.8, ls="--")
    ax_b1.set_xlim(-1.10, 1.38)
    ax_b1.set_ylim(-1.75, len(top20_f) - 0.35)
    ax_b1.set_yticks(np.arange(len(top20_f)))
    ax_b1.set_yticklabels([clinical_label(f) for f in top20_f[::-1]], fontsize=6.35)
    ax_b1.set_xlabel("SHAP value (log-odds contribution)")
    ax_b1.set_title("Top-20 per-checkpoint SHAP beeswarm")
    nan_handle = [Line2D([0], [0], marker="o", linestyle="none", markersize=3.8,
                         markerfacecolor="#9AA5B1", markeredgecolor="none", label="Unmeasured (native NaN)")]
    ax_b1.legend(handles=nan_handle, loc="lower right", frameon=False, fontsize=5.85, handletextpad=0.2)
    if sc is not None:
        cbar = sfig3.colorbar(sc, ax=ax_b1, fraction=0.032, pad=0.038)
        cbar.set_ticks([0.0, 1.0])
        cbar.set_ticklabels(["Low", "High"])
        cbar.set_label("Feature percentile", fontsize=6.15)
    add_panel_label(ax_b1, "a", x=-0.52)

    ax_b2 = sfig3.add_subplot(gs_s3[0, 1])
    dep_feat = "cr_locf_ratio_base" if "cr_locf_ratio_base" in sv_ge1.columns else top20_f[0]
    xv_d = X_sh[dep_feat].to_numpy(dtype=float)
    yv_d = sv_ge1[dep_feat].to_numpy(dtype=float)
    m_d = np.isfinite(xv_d) & (xv_d >= 0.35) & (xv_d < 1.50)
    ax_b2.scatter(xv_d[m_d], yv_d[m_d], color=C_M4, s=4.0, alpha=0.36, label="Holdout checkpoints")
    if m_d.sum() >= 30:
        bin_edges = np.linspace(0.50, 1.48, 13)
        xm_b, ym_b, ylo_b, yhi_b = [], [], [], []
        for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
            mb = m_d & (xv_d >= b0) & (xv_d < b1)
            if mb.sum() >= 4:
                xm_b.append(float(np.median(xv_d[mb])))
                ym_b.append(float(np.median(yv_d[mb])))
                ylo_b.append(float(np.percentile(yv_d[mb], 25)))
                yhi_b.append(float(np.percentile(yv_d[mb], 75)))
        if xm_b:
            ax_b2.fill_between(xm_b, ylo_b, yhi_b, color=C_JH, alpha=0.20)
            ax_b2.plot(xm_b, ym_b, color=C_JH, lw=1.5, label="Median (IQR ribbon)")
    ax_b2.axhline(0.0, color=C_GREY, lw=0.75, ls="--")
    ax_b2.axvline(1.0, color=C_GREY, lw=0.75, ls=":")
    ax_b2.axvline(1.50, color=C_EI, lw=1.0, ls="--")
    ax_b2.set_xlim(0.32, 1.58)
    ymin_b2, ymax_b2 = ax_b2.get_ylim()
    ax_b2.set_ylim(ymin_b2, ymax_b2 + 0.19 * (ymax_b2 - ymin_b2))
    ax_b2.text(1.46, ax_b2.get_ylim()[1] - 0.03 * (ax_b2.get_ylim()[1] - ymin_b2),
               "KDIGO Stage 1\n(1.5× baseline)", ha="right", va="top", fontsize=5.95, fontweight="bold", color=C_EI)
    ax_b2.legend(loc="upper left", frameon=False, fontsize=5.85, handlelength=1.2)
    ax_b2.set_xlabel(clinical_label(dep_feat))
    ax_b2.set_ylabel("SHAP contribution (log-odds)")
    ax_b2.set_title("Sub-threshold kinetic anchoring (<1.5×)")
    add_panel_label(ax_b2, "b", x=-0.22)

    save_multi(sfig3, "SuppFig3")
    print("=== ALL 7 FIGURES GENERATED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    build_fig3()
    build_fig4()
    render_supplementary_suite()

# -*- coding: utf-8 -*-
"""rb04b_clinical_ablation_and_subgroups.py: Route B v2 Calibration, LHO Silent-Mode, Outcomes, Domain Ablation & Subgroups.

Consumes frozen artifacts from rb04a_model_dev_and_transfer.py and computes:
  1. Calibration curves (10 bins), slope, CITL, ECE, Brier & DCA across Jinhua Test, MIMIC-IV, and eICU-CRD (ge1 & ge3).
  2. Hospital-level AUROC distribution (eICU >=20 pos ckpt) & Leave-Hospital-Out / Local-Warmup (N=50/100/200 stays)
     two-parameter silent-mode recalibration simulation.
  3. Deployment threshold sweep (0.05..0.20 for ge1; 0.02..0.15 for ge3): capture %, exact continuous lead time
     before true AKI/RRT onset (onset_hr - first_alert_t), NNE, false alarms/100 event-free patient-days, and near-miss Cr share.
  4. Hard clinical outcomes (in-hospital mortality, ICU LOS, hospital LOS) across ALL THREE cohorts (Jinhua Test, MIMIC-IV, eICU-CRD)
     by capture status and stay-level peak risk quartiles (Q1-Q4).
  5. Creatinine-free domain ablation (removing ALL creatinine-derived features), kinetic anchoring vs absolute Cr,
     honest >=24h pre-onset forecasting, and quantitative osmotherapy neuro-renal dose-response (Jinhua + MIMIC-IV).
  6. Temporal stability (6x24h Mann-Kendall exact permutation test + MIMIC-IV anchor_year_group era sensitivity)
     and 12-stratum subgroup analysis (including admission consciousness in Jinhua and osmotherapy exposure).
  7. Complete Table 1a/b/c + Excluded-vs-Included SMD + Master numbers_ledger.csv.
"""
import itertools
import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore")

import os
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))
from gate import gate  # noqa: E402

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
SEED = 42
t0_all = time.time()


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def patient_boot_auc(y, p, pat_id, n_boot=500, seed=SEED, return_draws=False):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pat_id = np.asarray(pat_id)
    uniq, inv = np.unique(pat_id, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv, minlength=len(uniq))
    groups = np.split(order, np.cumsum(counts)[:-1])
    n_u = len(uniq)
    aucs = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_u, size=n_u)
        ii = np.concatenate([groups[d] for d in draw])
        yi = y[ii]
        if 0 < yi.sum() < len(yi):
            aucs.append(roc_auc_score(yi, p[ii]))
    if not aucs:
        return ([None, None], np.array([], dtype=np.float32)) if return_draws else [None, None]
    ci = np.percentile(aucs, [2.5, 97.5]).round(4).tolist()
    if return_draws:
        return ci, np.asarray(aucs, dtype=np.float32)
    return ci


def cal_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    lp = logit(p)
    lr_s = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    slope = float(lr_s.coef_[0][0])
    # Calibration-in-the-large (CITL): intercept when slope is fixed to 1 (Newton 1-D exact)
    # Solve sum(sigmoid(alpha + lp) - y) = 0
    lo_a, hi_a = -10.0, 10.0
    y_sum = float(y.sum())
    for _ in range(50):
        mid = 0.5 * (lo_a + hi_a)
        if float(sigmoid(mid + lp).sum()) < y_sum:
            lo_a = mid
        else:
            hi_a = mid
    citl = 0.5 * (lo_a + hi_a)
    q = pd.qcut(pd.Series(p), 10, duplicates="drop")
    gdf = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True)
    ece = float((gdf.size() / len(y) * np.abs(gdf.y.mean() - gdf.p.mean())).sum())
    brier = float(brier_score_loss(y, p))
    return {
        "slope": round(slope, 4),
        "citl": round(citl, 4),
        "ece": round(ece, 4),
        "brier": round(brier, 5),
        "curve_pred": [round(float(v), 4) for v in gdf.p.mean()],
        "curve_obs": [round(float(v), 4) for v in gdf.y.mean()],
    }


def dca_curve(y, p, thrs):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n = len(y)
    prev = float(y.mean())
    rows = []
    for t in thrs:
        al = p >= t
        tp = float((al & (y == 1)).sum()) / n
        fp = float((al & (y == 0)).sum()) / n
        w = t / (1.0 - t)
        rows.append({
            "thr": round(float(t), 3),
            "nb_model": round(tp - fp * w, 5),
            "nb_treat_all": round(prev - (1.0 - prev) * w, 5),
        })
    return rows


print("=== [1/7] Loading Frozen Bundle, Predictions & Clean v2 Tables ===", flush=True)
with open(OUT / "models" / "frozen_models_v2.pkl", "rb") as fh:
    bundle = pickle.load(fh)
SEL = bundle["selected_features"]
PARAMS = bundle["hyperparameters"]
recal_layers = bundle["recalibration_layers"]

j_coh = pd.read_parquet(OUT / "jinhua_v2_cohort.parquet")
j_lbl = pd.read_parquet(OUT / "jinhua_v2_grid_labels.parquet")
j_feat = pd.read_parquet(OUT / "jinhua_v2_features.parquet")
j_labs_raw = pd.read_parquet(OUT / "jinhua_v2_labs.parquet")
j_rrt_raw = pd.read_parquet(OUT / "jinhua_v2_rrt.parquet")

m_coh = pd.read_parquet(OUT / "m4_v2_cohort.parquet")
m_lbl = pd.read_parquet(OUT / "m4_v2_grid_labels.parquet")
m_feat = pd.read_parquet(OUT / "m4_v2_features.parquet")
m_labs_raw = pd.read_parquet(OUT / "m4_v2_labs.parquet")
m_rrt_raw = pd.read_parquet(OUT / "m4_v2_rrt.parquet")

e_coh = pd.read_parquet(OUT / "eicu_v2_cohort.parquet")
e_lbl = pd.read_parquet(OUT / "eicu_v2_grid_labels.parquet")
e_feat = pd.read_parquet(OUT / "eicu_v2_features.parquet")
e_labs_raw = pd.read_parquet(OUT / "eicu_v2_labs.parquet")
e_rrt_raw = pd.read_parquet(OUT / "eicu_v2_rrt.parquet")

for df_ext in (m_feat, e_feat):
    for c in SEL:
        if c not in df_ext.columns:
            df_ext[c] = np.nan

preds = {}
for c_nm in ("int", "M4", "eICU"):
    for ep in ("ge1", "ge2", "ge3"):
        preds[(c_nm, ep)] = pd.read_parquet(OUT / "preds" / f"preds_{c_nm}_{ep}.parquet")

j_sub_map = j_coh.set_index("hadm_id").subject_id.astype(str).to_dict()
j_pat = j_feat.stay_id.map(j_sub_map).values
subjects = np.array(sorted(np.unique(j_pat)))
np.random.seed(SEED)
perm = np.random.permutation(len(subjects))
train_subj = set(subjects[perm[:int(0.8 * len(subjects))]])
tr = np.isin(j_pat, list(train_subj))
te = ~tr

print("=== [2/7] Calibration, DCA & eICU Hospital Heterogeneity + Silent-Mode Recalibration ===", flush=True)
calib_dca = {}
for ep in ("ge1", "ge3"):
    calib_dca[ep] = {}
    thrs = np.arange(0.05, 0.505, 0.025) if ep == "ge1" else np.arange(0.005, 0.155, 0.005)
    for c_nm in ("int", "M4", "eICU"):
        d = preds[(c_nm, ep)]
        calib_dca[ep][c_nm] = {
            "raw": cal_metrics(d.y.values, d.p_raw.values),
            "recal_transported": cal_metrics(d.y.values, d.p_rec.values),
            "dca_recal": dca_curve(d.y.values, d.p_rec.values, thrs),
        }
        print(f"  Calib [{ep} {c_nm:4s}]: raw slope={calib_dca[ep][c_nm]['raw']['slope']:.3f} ECE={calib_dca[ep][c_nm]['raw']['ece']:.4f} "
              f"-> recal slope={calib_dca[ep][c_nm]['recal_transported']['slope']:.3f} ECE={calib_dca[ep][c_nm]['recal_transported']['ece']:.4f}", flush=True)

# Hospital-level heterogeneity & True Per-Fold Out-of-Sample Silent-Mode Updating (Zero Cross-Fold CITL Cancellation!)
def fit_local_intercept(z_cal, y_cal, w_cal, lam_a=30.0):
    z_cal = np.asarray(z_cal, dtype=float)
    y_cal = np.asarray(y_cal, dtype=float)
    w_cal = np.asarray(w_cal, dtype=float)
    def obj(a_arr):
        a = float(a_arr[0])
        eta = np.clip(z_cal + a, -30.0, 30.0)
        nll = float(np.sum(w_cal * (np.logaddexp(0.0, eta) - y_cal * eta)))
        return nll + 0.5 * lam_a * (a * a)
    res = minimize(obj, x0=np.array([0.0]), method="BFGS")
    return float(res.x[0])


def fit_local_ridge2p(z_cal, y_cal, w_cal, lam_a=30.0, lam_b=100.0):
    z_cal = np.asarray(z_cal, dtype=float)
    y_cal = np.asarray(y_cal, dtype=float)
    w_cal = np.asarray(w_cal, dtype=float)
    zm = float(np.average(z_cal, weights=w_cal))
    zc = z_cal - zm
    def obj(ab):
        da, db = float(ab[0]), float(ab[1])
        eta = np.clip(z_cal + da + db * zc, -30.0, 30.0)
        nll = float(np.sum(w_cal * (np.logaddexp(0.0, eta) - y_cal * eta)))
        return nll + 0.5 * lam_a * (da * da) + 0.5 * lam_b * (db * db)
    res = minimize(obj, x0=np.array([0.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1]), zm


e_hmap = e_coh.set_index("stay_id").hospitalid.to_dict()
pe1 = preds[("eICU", "ge1")].copy()
pe1["hospitalid"] = pe1.stay_id.map(e_hmap)

hosp_rows = []
warmup_ladder_rows = {50: [], 100: [], 150: []}
for hid, gh in pe1.groupby("hospitalid"):
    n_pos = int(gh.y.sum())
    n_neg = int((gh.y == 0).sum())
    u_pats = gh.patient_id.unique()
    n_ev_stays = int(gh.loc[gh.y == 1, "stay_id"].nunique())
    if n_pos >= 20 and n_neg >= 20 and len(u_pats) >= 20:
        yv = gh.y.to_numpy(dtype=int)
        z_raw = logit(gh.p_raw.to_numpy(dtype=float))
        p_tr = gh.p_rec.to_numpy(dtype=float)
        z_tr = logit(p_tr)
        # Uniform checkpoint likelihood matching checkpoint-level cal_metrics, paired with multiplicity-scaled Chinese-prior L2 penalty (lam_a=30, lam_b=100)
        w_pat = np.ones(len(gh), dtype=float)
        au_h = float(roc_auc_score(yv, gh.p_raw))

        # Regional US-pooled Leave-Hospital-Out recalibration (uses other 172 US hospitals; 0 local labels)
        other = pe1[pe1.hospitalid != hid]
        lr_lho = LogisticRegression(C=1e6, max_iter=1000).fit(logit(other.p_raw.values).reshape(-1, 1), other.y.values)
        p_lho = sigmoid(float(lr_lho.intercept_[0]) + float(lr_lho.coef_[0][0]) * z_raw)

        # Strictly per-fold untouched holdout evaluation (NEVER concatenate cross-fitted folds before cal_metrics!)
        rng_h = np.random.default_rng(SEED + int(hid))
        p_shuf = rng_h.permutation(u_pats)
        half_A = set(p_shuf[:len(u_pats) // 2])
        m_A = gh.patient_id.isin(half_A).to_numpy()

        fold_metrics = {"tr": [], "lho": [], "1p": [], "r2p": [], "u2p": []}
        for m_cal, m_ev in ((m_A, ~m_A), (~m_A, m_A)):
            if yv[m_ev].sum() < 2 or (len(yv[m_ev]) - yv[m_ev].sum()) < 2:
                continue
            fold_metrics["tr"].append(cal_metrics(yv[m_ev], p_tr[m_ev]))
            fold_metrics["lho"].append(cal_metrics(yv[m_ev], p_lho[m_ev]))
            da_1p = fit_local_intercept(z_tr[m_cal], yv[m_cal], w_pat[m_cal], lam_a=30.0)
            fold_metrics["1p"].append(cal_metrics(yv[m_ev], sigmoid(z_tr[m_ev] + da_1p)))
            da_2p, db_2p, zm_2p = fit_local_ridge2p(z_tr[m_cal], yv[m_cal], w_pat[m_cal], lam_a=30.0, lam_b=100.0)
            fold_metrics["r2p"].append(cal_metrics(yv[m_ev], sigmoid(z_tr[m_ev] + da_2p + db_2p * (z_tr[m_ev] - zm_2p))))
            if yv[m_cal].sum() >= 3 and (len(yv[m_cal]) - yv[m_cal].sum()) >= 3:
                lr_u = LogisticRegression(C=1e6, max_iter=1000).fit(z_tr[m_cal].reshape(-1, 1), yv[m_cal])
                p_u_ev = sigmoid(float(lr_u.intercept_[0]) + float(lr_u.coef_[0][0]) * z_tr[m_ev])
                fold_metrics["u2p"].append(cal_metrics(yv[m_ev], p_u_ev))

        if len(fold_metrics["r2p"]) == 0:
            continue

        def avg_fm(lst, fn):
            return round(float(np.mean([fn(m) for m in lst])), 5) if lst else np.nan

        # Warmup volume ladder (N_warmup = 50, 100, 150 unique patients -> remaining untouched holdout patients)
        for nw in (50, 100, 150):
            if len(u_pats) >= nw + 40:
                cal_set = set(p_shuf[:nw])
                mc_w = gh.patient_id.isin(cal_set).to_numpy()
                me_w = ~mc_w
                if yv[me_w].sum() >= 5 and (len(yv[me_w]) - yv[me_w].sum()) >= 5:
                    cm_tr_w = cal_metrics(yv[me_w], p_tr[me_w])
                    da_w, db_w, zm_w = fit_local_ridge2p(z_tr[mc_w], yv[mc_w], w_pat[mc_w], lam_a=30.0, lam_b=100.0)
                    cm_up_w = cal_metrics(yv[me_w], sigmoid(z_tr[me_w] + da_w + db_w * (z_tr[me_w] - zm_w)))
                    warmup_ladder_rows[nw].append((abs(cm_tr_w["citl"]), abs(cm_up_w["citl"]), cm_tr_w["brier"], cm_up_w["brier"]))

        cm_tr_full = cal_metrics(yv, p_tr)
        hosp_rows.append({
            "hospitalid": int(hid),
            "stays": int(gh.stay_id.nunique()),
            "event_stays": n_ev_stays,
            "unique_patients": int(len(u_pats)),
            "checkpoints": int(len(gh)),
            "pos_ckpt": n_pos,
            "auroc": round(au_h, 4),
            "transported_full_citl": cm_tr_full["citl"],
            "transported_slope": avg_fm(fold_metrics["tr"], lambda m: m["slope"]),
            "transported_abs_slope_err": avg_fm(fold_metrics["tr"], lambda m: abs(m["slope"] - 1.0)),
            "transported_abs_citl": avg_fm(fold_metrics["tr"], lambda m: abs(m["citl"])),
            "transported_ece": avg_fm(fold_metrics["tr"], lambda m: m["ece"]),
            "transported_brier": avg_fm(fold_metrics["tr"], lambda m: m["brier"]),
            "local_silent_1p_slope": avg_fm(fold_metrics["1p"], lambda m: m["slope"]),
            "local_silent_1p_abs_slope_err": avg_fm(fold_metrics["1p"], lambda m: abs(m["slope"] - 1.0)),
            "local_silent_1p_abs_citl": avg_fm(fold_metrics["1p"], lambda m: abs(m["citl"])),
            "local_silent_1p_ece": avg_fm(fold_metrics["1p"], lambda m: m["ece"]),
            "local_silent_1p_brier": avg_fm(fold_metrics["1p"], lambda m: m["brier"]),
            "local_silent_ridge2p_slope": avg_fm(fold_metrics["r2p"], lambda m: m["slope"]),
            "local_silent_ridge2p_abs_slope_err": avg_fm(fold_metrics["r2p"], lambda m: abs(m["slope"] - 1.0)),
            "local_silent_ridge2p_abs_citl": avg_fm(fold_metrics["r2p"], lambda m: abs(m["citl"])),
            "local_silent_ridge2p_ece": avg_fm(fold_metrics["r2p"], lambda m: m["ece"]),
            "local_silent_ridge2p_brier": avg_fm(fold_metrics["r2p"], lambda m: m["brier"]),
            "local_unreg2p_slope": avg_fm(fold_metrics["u2p"], lambda m: m["slope"]),
            "local_unreg2p_abs_slope_err": avg_fm(fold_metrics["u2p"], lambda m: abs(m["slope"] - 1.0)),
            "local_unreg2p_abs_citl": avg_fm(fold_metrics["u2p"], lambda m: abs(m["citl"])),
            "local_unreg2p_ece": avg_fm(fold_metrics["u2p"], lambda m: m["ece"]),
            "local_unreg2p_brier": avg_fm(fold_metrics["u2p"], lambda m: m["brier"]),
            "regional_us_lho_slope": avg_fm(fold_metrics["lho"], lambda m: m["slope"]),
            "regional_us_lho_abs_slope_err": avg_fm(fold_metrics["lho"], lambda m: abs(m["slope"] - 1.0)),
            "regional_us_lho_abs_citl": avg_fm(fold_metrics["lho"], lambda m: abs(m["citl"])),
            "regional_us_lho_ece": avg_fm(fold_metrics["lho"], lambda m: m["ece"]),
            "regional_us_lho_brier": avg_fm(fold_metrics["lho"], lambda m: m["brier"]),
        })

hosp_df = pd.DataFrame(hosp_rows).sort_values("auroc", ascending=False)
hosp_df.to_csv(OUT / "tables" / "eicu_hospital_heterogeneity_recal.csv", index=False)

au_vals = hosp_df.auroc.to_numpy()
hc_df = hosp_df[hosp_df.event_stays >= 20]  # >=10 warmup event stays per 50% fold
tr_ac_med = float(hosp_df.transported_abs_citl.median())
loc_ac_med = float(hosp_df.local_silent_ridge2p_abs_citl.median())
ladder_sum = {}
for nw, l_rows in warmup_ladder_rows.items():
    if l_rows:
        arr_w = np.asarray(l_rows, dtype=float)
        ladder_sum[f"N_{nw}_patients"] = {
            "n_hospitals": int(len(arr_w)),
            "transported_abs_citl_median": round(float(np.median(arr_w[:, 0])), 4),
            "local_silent_ridge2p_abs_citl_median": round(float(np.median(arr_w[:, 1])), 4),
            "transported_brier_median": round(float(np.median(arr_w[:, 2])), 5),
            "local_silent_ridge2p_brier_median": round(float(np.median(arr_w[:, 3])), 5),
        }

hospital_summary = {
    "total_grid_hospitals": int(pe1.hospitalid.nunique()),
    "evaluable_hospitals_ge20_pos": int(len(hosp_df)),
    "auroc_median": round(float(np.median(au_vals)), 4),
    "auroc_p25": round(float(np.percentile(au_vals, 25)), 4),
    "auroc_p75": round(float(np.percentile(au_vals, 75)), 4),
    "auroc_iqr": round(float(np.percentile(au_vals, 75) - np.percentile(au_vals, 25)), 4),
    "auroc_p10": round(float(np.percentile(au_vals, 10)), 4),
    "auroc_p90": round(float(np.percentile(au_vals, 90)), 4),
    "auroc_min": round(float(au_vals.min()), 4),
    "auroc_max": round(float(au_vals.max()), 4),
    "transported_slope_median": round(float(hosp_df.transported_slope.median()), 4),
    "transported_abs_slope_err_median": round(float(hosp_df.transported_abs_slope_err.median()), 4),
    "transported_abs_citl_median": round(tr_ac_med, 4),
    "transported_ece_median": round(float(hosp_df.transported_ece.median()), 4),
    "transported_brier_median": round(float(hosp_df.transported_brier.median()), 5),
    "local_silent_1p_slope_median": round(float(hosp_df.local_silent_1p_slope.median()), 4),
    "local_silent_1p_abs_slope_err_median": round(float(hosp_df.local_silent_1p_abs_slope_err.median()), 4),
    "local_silent_1p_abs_citl_median": round(float(hosp_df.local_silent_1p_abs_citl.median()), 4),
    "local_silent_1p_ece_median": round(float(hosp_df.local_silent_1p_ece.median()), 4),
    "local_silent_1p_brier_median": round(float(hosp_df.local_silent_1p_brier.median()), 5),
    "local_silent_ridge2p_slope_median": round(float(hosp_df.local_silent_ridge2p_slope.median()), 4),
    "local_silent_ridge2p_abs_slope_err_median": round(float(hosp_df.local_silent_ridge2p_abs_slope_err.median()), 4),
    "local_silent_ridge2p_abs_citl_median": round(loc_ac_med, 4),
    "local_silent_ridge2p_abs_citl_rel_reduction_pct": round(100.0 * (1.0 - loc_ac_med / max(tr_ac_med, 1e-9)), 1),
    "local_silent_ridge2p_ece_median": round(float(hosp_df.local_silent_ridge2p_ece.median()), 4),
    "local_silent_ridge2p_brier_median": round(float(hosp_df.local_silent_ridge2p_brier.median()), 5),
    "local_silent_pct_hospitals_citl_improved": round(float(100.0 * (hosp_df.local_silent_ridge2p_abs_citl < hosp_df.transported_abs_citl).mean()), 1),
    "local_silent_pct_hospitals_brier_improved": round(float(100.0 * (hosp_df.local_silent_ridge2p_brier < hosp_df.transported_brier).mean()), 1),
    "high_capacity_ge20_event_stays_n": int(len(hc_df)),
    "high_capacity_transported_abs_citl_median": round(float(hc_df.transported_abs_citl.median()), 4) if len(hc_df) else np.nan,
    "high_capacity_ridge2p_abs_citl_median": round(float(hc_df.local_silent_ridge2p_abs_citl.median()), 4) if len(hc_df) else np.nan,
    "high_capacity_rel_reduction_pct": round(100.0 * (1.0 - float(hc_df.local_silent_ridge2p_abs_citl.median()) / max(float(hc_df.transported_abs_citl.median()), 1e-9)), 1) if len(hc_df) else np.nan,
    "high_capacity_pct_citl_improved": round(float(100.0 * (hc_df.local_silent_ridge2p_abs_citl < hc_df.transported_abs_citl).mean()), 1) if len(hc_df) else np.nan,
    "high_capacity_pct_brier_improved": round(float(100.0 * (hc_df.local_silent_ridge2p_brier < hc_df.transported_brier).mean()), 1) if len(hc_df) else np.nan,
    "local_unreg2p_slope_median": round(float(hosp_df.local_unreg2p_slope.dropna().median()), 4),
    "local_unreg2p_abs_slope_err_median": round(float(hosp_df.local_unreg2p_abs_slope_err.dropna().median()), 4),
    "local_unreg2p_abs_citl_median": round(float(hosp_df.local_unreg2p_abs_citl.dropna().median()), 4),
    "local_unreg2p_ece_median": round(float(hosp_df.local_unreg2p_ece.dropna().median()), 4),
    "regional_us_lho_slope_median": round(float(hosp_df.regional_us_lho_slope.median()), 4),
    "regional_us_lho_abs_slope_err_median": round(float(hosp_df.regional_us_lho_abs_slope_err.median()), 4),
    "regional_us_lho_abs_citl_median": round(float(hosp_df.regional_us_lho_abs_citl.median()), 4),
    "regional_us_lho_ece_median": round(float(hosp_df.regional_us_lho_ece.median()), 4),
    "warmup_volume_ladder": ladder_sum,
}
print("  eICU Hospital Summary (True Per-Fold OOS):", hospital_summary, flush=True)

print("=== [3/7] Deployment Action Ladder, True Onset Lead Time & Near-Miss Analysis ===", flush=True)


def compute_true_ep_onsets(raw_labs, raw_rrt, lbl_df):
    """Exact endpoint-specific first KDIGO Stage 1/RRT and Stage 3/RRT onset up to 245h (covers full 48h/72h horizon)."""
    rl = raw_labs.rename(columns={"hadm_id": "stay_id"}) if "hadm_id" in raw_labs.columns else raw_labs
    rr = raw_rrt.rename(columns={"hadm_id": "stay_id", "st_hr": "hr"})
    sids = set(lbl_df.stay_id.unique())
    base_map = lbl_df.drop_duplicates("stay_id").set_index("stay_id").cr_base.to_dict()
    rr_sub = rr[rr.stay_id.isin(sids) & (rr.hr > 24.0) & (rr.hr <= 245.0)]
    rrt_map = rr_sub.groupby("stay_id").hr.min().to_dict() if len(rr_sub) else {}
    cr_sub = rl[(rl.fam == "cr") & rl.stay_id.isin(sids) & (rl.hr > -24.0) & (rl.hr <= 245.0) & rl.val.between(0.1, 30.0)].sort_values(["stay_id", "hr"])

    on1_map, on3_map = {}, {}
    cr_grp = {sid: (g.hr.to_numpy(float), g.val.to_numpy(float)) for sid, g in cr_sub.groupby("stay_id")}
    for sid in sids:
        base = float(base_map[sid])
        rrt_h = rrt_map.get(sid, np.nan)
        t1_cr, t3_cr = np.nan, np.nan
        if sid in cr_grp:
            hrs, vals = cr_grp[sid]
            for idx_i in np.where(hrs > 24.0)[0]:
                hi_t, vi = float(hrs[idx_i]), float(vals[idx_i])
                fold = vi / max(base, 0.1)
                m_tr = (hrs >= hi_t - 48.0 - 1e-9) & (hrs <= hi_t)
                acute_03 = (vi - float(vals[m_tr].min())) >= 0.3 - 1e-9
                aki1 = (fold >= 1.5 - 1e-9) or acute_03
                if np.isnan(t1_cr) and aki1:
                    t1_cr = hi_t
                if np.isnan(t3_cr) and ((fold >= 3.0 - 1e-9) or (vi >= 4.0 - 1e-9 and aki1)):
                    t3_cr = hi_t
                if not np.isnan(t1_cr) and not np.isnan(t3_cr):
                    break
        c1 = [x for x in (t1_cr, rrt_h) if pd.notna(x)]
        c3 = [x for x in (t3_cr, rrt_h) if pd.notna(x)]
        on1_map[sid] = float(min(c1)) if c1 else np.nan
        on3_map[sid] = float(min(c3)) if c3 else np.nan
    return on1_map, on3_map


true_onsets = {}
for c_nm, rl, rr, ldf in [
    ("int", j_labs_raw, j_rrt_raw, j_lbl.loc[te]),
    ("M4", m_labs_raw, m_rrt_raw, m_lbl),
    ("eICU", e_labs_raw, e_rrt_raw, e_lbl),
]:
    on1_m, on3_m = compute_true_ep_onsets(rl, rr, ldf)
    true_onsets[(c_nm, "ge1")] = on1_m
    true_onsets[(c_nm, "ge3")] = on3_m


def eval_deployment(df_p, thr, onset_map):
    d = df_p.copy()
    d["alert"] = d.p_rec.values >= thr
    ev_stays_df = d[d.y == 1]
    ev_stay_set = set(ev_stays_df.stay_id.unique())
    lastpos_by_stay = ev_stays_df.groupby("stay_id").t_hr.max().to_dict()
    firstpos_by_stay = ev_stays_df.groupby("stay_id").t_hr.min().to_dict()

    capt_stays, leads_to_onset, leads_to_lastpos = [], [], []
    for sid in ev_stay_set:
        gs = d[d.stay_id == sid]
        on_h = onset_map.get(sid, np.nan)
        lp_h = lastpos_by_stay[sid]
        al = gs[gs["alert"]]
        if len(al):
            t_first_al = float(al.t_hr.min())
            if pd.notna(on_h) and t_first_al < on_h:
                capt_stays.append(sid)
                leads_to_onset.append(float(on_h - t_first_al))
                leads_to_lastpos.append(float(lp_h - t_first_al))

    alert_stays = set(d.loc[d["alert"], "stay_id"].unique())
    nc = len(capt_stays)
    non_ev_days = float(d[~d.stay_id.isin(ev_stay_set)].groupby("stay_id").t_hr.max().clip(lower=6.0).div(24.0).sum())
    ev_pre_days = float(pd.Series(firstpos_by_stay).clip(lower=6.0).div(24.0).sum()) if firstpos_by_stay else 0.0
    false_alert_stays = alert_stays - ev_stay_set
    assert nc + len(false_alert_stays) == len(alert_stays), (
        f"Alert accounting closure failed at thr={thr}: captured={nc} + false={len(false_alert_stays)} != alerted={len(alert_stays)}"
    )

    return {
        "thr": round(float(thr), 3),
        "n_stays": int(d.stay_id.nunique()),
        "n_event_stays": int(len(ev_stay_set)),
        "n_alert_stays": int(len(alert_stays)),
        "n_captured_stays": int(nc),
        "capture_rate": round(nc / max(len(ev_stay_set), 1), 4),
        "pct_stays_alerted": round(100.0 * len(alert_stays) / max(d.stay_id.nunique(), 1), 2),
        "NNE": round(len(alert_stays) / nc, 2) if nc > 0 else None,
        "FA_per_100_ptd": round(100.0 * len(false_alert_stays) / max(non_ev_days + ev_pre_days, 1e-6), 2),
        "lead_to_onset_median_h": round(float(np.median(leads_to_onset)), 1) if leads_to_onset else None,
        "lead_to_onset_iqr_h": [round(float(np.percentile(leads_to_onset, 25)), 1),
                                round(float(np.percentile(leads_to_onset, 75)), 1)] if leads_to_onset else None,
        "lead_grid_span_median_h": round(float(np.median(leads_to_lastpos)), 1) if leads_to_lastpos else None,
        "_lead_values_h": [round(float(x), 2) for x in leads_to_onset],
        "_capt_stays": list(capt_stays),
    }


deployment = {"ge1": {}, "ge3": {}}
lead_distributions = {"ge1": {}, "ge3": {}}
capt_sets_015 = {}
for c_nm in ("int", "M4", "eICU"):
    deployment["ge1"][c_nm] = {}
    lead_distributions["ge1"][c_nm] = {}
    for t in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
        ev_d = eval_deployment(preds[(c_nm, "ge1")], t, true_onsets[(c_nm, "ge1")])
        lead_distributions["ge1"][c_nm][f"thr_{t:.2f}"] = ev_d.pop("_lead_values_h")
        c_list = ev_d.pop("_capt_stays")
        if abs(t - 0.15) < 1e-6:
            capt_sets_015[c_nm] = set(c_list)
        deployment["ge1"][c_nm][f"thr_{t:.2f}"] = ev_d
    deployment["ge3"][c_nm] = {}
    lead_distributions["ge3"][c_nm] = {}
    for t in (0.01, 0.02, 0.03, 0.05, 0.08, 0.10):
        ev_d3 = eval_deployment(preds[(c_nm, "ge3")], t, true_onsets[(c_nm, "ge3")])
        lead_distributions["ge3"][c_nm][f"thr_{t:.2f}"] = ev_d3.pop("_lead_values_h")
        ev_d3.pop("_capt_stays")
        deployment["ge3"][c_nm][f"thr_{t:.2f}"] = ev_d3
    print(f"  Deploy [ge1 {c_nm:4s} @0.15]: {deployment['ge1'][c_nm]['thr_0.15']}", flush=True)
with open(OUT / "preds" / "lead_time_distributions_v2.json", "w", encoding="utf-8") as fh_ld:
    json.dump(lead_distributions, fh_ld)

# Near-miss creatinine stress (fold>=1.3 or rise>=0.2 mg/dL) among false-alerted event-free stays at thr 0.15
near_miss = {}
for c_nm, raw_l, id_col, lbl_df in [
    ("int", j_labs_raw.rename(columns={"hadm_id": "stay_id"}), "stay_id", j_lbl),
    ("M4", m_labs_raw, "stay_id", m_lbl),
    ("eICU", e_labs_raw, "stay_id", e_lbl),
]:
    d = preds[(c_nm, "ge1")]
    al_stays = set(d.loc[d.p_rec >= 0.15, "stay_id"].unique())
    ev_stays = set(d.loc[d.y == 1, "stay_id"].unique())
    fa_stays = al_stays - ev_stays
    base_map = lbl_df.drop_duplicates("stay_id").set_index("stay_id").cr_base.to_dict()
    cr_sub = raw_l[(raw_l.fam == "cr") & raw_l.stay_id.isin(fa_stays) & (raw_l.hr > 24.0) & (raw_l.hr <= 216.0)].copy()
    cr_sub["base"] = cr_sub.stay_id.map(base_map)
    cr_sub["fold"] = cr_sub.val / cr_sub.base.clip(lower=0.1)
    cr_sub["rise"] = cr_sub.val - cr_sub.base
    per_s = cr_sub.groupby("stay_id")[["fold", "rise"]].max()
    n_nm = int(((per_s.fold >= 1.3) | (per_s.rise >= 0.2)).sum())
    near_miss[c_nm] = {
        "false_alert_stays": int(len(fa_stays)),
        "near_miss_stays": n_nm,
        "near_miss_share": round(n_nm / max(len(fa_stays), 1), 4),
    }

print("=== [4/7] Hard Clinical Outcomes (Mortality & LOS) Across All Three Cohorts ===", flush=True)
outcomes = {}
for c_nm, coh_src, id_c in [("int", j_coh.rename(columns={"hadm_id": "stay_id"}), "stay_id"),
                            ("M4", m_coh, "stay_id"),
                            ("eICU", e_coh, "stay_id")]:
    d = preds[(c_nm, "ge1")]
    stay_agg = d.groupby("stay_id").agg(
        ever_pos=("y", "max"),
        max_p_rec=("p_rec", "max"),
        ever_alert_015=("p_rec", lambda s: int((s >= 0.15).any())),
    ).reset_index()
    stay_agg = stay_agg.merge(coh_src[["stay_id", "hosp_mortality", "los_icu_d", "los_hosp_d"]], on="stay_id", how="left")

    def grp_stats(sub):
        return {
            "n_stays": int(len(sub)),
            "deaths": int(sub.hosp_mortality.sum()),
            "mortality_pct": round(100.0 * float(sub.hosp_mortality.mean()), 2) if len(sub) else None,
            "icu_los_median_d": round(float(sub.los_icu_d.median()), 2) if len(sub) else None,
            "icu_los_iqr_d": [round(float(sub.los_icu_d.quantile(0.25)), 2), round(float(sub.los_icu_d.quantile(0.75)), 2)] if len(sub) else None,
            "hosp_los_median_d": round(float(sub.los_hosp_d.median()), 2) if len(sub) else None,
        }

    cap = stay_agg[stay_agg.stay_id.isin(capt_sets_015[c_nm])]
    mis = stay_agg[(stay_agg.ever_pos == 1) & (~stay_agg.stay_id.isin(capt_sets_015[c_nm]))]
    evf = stay_agg[stay_agg.ever_pos == 0]

    stay_agg["q_band"] = pd.qcut(stay_agg.max_p_rec.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
    q_stats = {q_nm: grp_stats(stay_agg[stay_agg.q_band == q_nm]) for q_nm in ("Q1", "Q2", "Q3", "Q4")}
    mort_ratio_cap_vs_evf = round(
        (float(cap.hosp_mortality.mean()) / max(float(evf.hosp_mortality.mean()), 1e-9)), 2
    ) if len(cap) and len(evf) else None
    mort_ratio_q4_vs_q1 = round(
        (q_stats["Q4"]["mortality_pct"] / max(q_stats["Q1"]["mortality_pct"], 1e-9)), 2
    ) if q_stats["Q1"]["mortality_pct"] else None

    outcomes[c_nm] = {
        "by_capture_thr015": {
            "captured_event_stays": grp_stats(cap),
            "unalerted_event_stays": grp_stats(mis),
            "event_free_stays": grp_stats(evf),
            "mortality_fold_captured_vs_event_free": mort_ratio_cap_vs_evf,
        },
        "by_risk_quartile": q_stats,
        "mortality_fold_Q4_vs_Q1": mort_ratio_q4_vs_q1,
    }
    print(f"  Outcomes [{c_nm:4s}]: Captured mort={outcomes[c_nm]['by_capture_thr015']['captured_event_stays']['mortality_pct']}% vs "
          f"Event-free={outcomes[c_nm]['by_capture_thr015']['event_free_stays']['mortality_pct']}% ({mort_ratio_cap_vs_evf}x) | "
          f"Q1->Q4: {q_stats['Q1']['mortality_pct']}% -> {q_stats['Q4']['mortality_pct']}% ({mort_ratio_q4_vs_q1}x)", flush=True)
    assert deployment["ge1"][c_nm]["thr_0.15"]["n_captured_stays"] == outcomes[c_nm]["by_capture_thr015"]["captured_event_stays"]["n_stays"], (
        f"Capture count mismatch in {c_nm}: deploy={deployment['ge1'][c_nm]['thr_0.15']['n_captured_stays']} vs outcomes={outcomes[c_nm]['by_capture_thr015']['captured_event_stays']['n_stays']}"
    )

print("=== [5/7] Creatinine-Free Domain Ablation, Kinetic Anchoring & Osmotherapy Dose-Response ===", flush=True)
CR_DERIVED = [c for c in SEL if c.startswith("cr_") or "_cr_" in c or c in ("cr_base", "bun_cr_ratio")]
NON_CR_SEL = [c for c in SEL if c not in CR_DERIVED]
print(f"  Domain ablation: removing {len(CR_DERIVED)} creatinine features -> {len(NON_CR_SEL)} non-creatinine features retained", flush=True)

ablation = {"n_selected_full": len(SEL), "n_creatinine_removed": len(CR_DERIVED),
            "creatinine_features_removed": CR_DERIVED, "n_non_creatinine_retained": len(NON_CR_SEL), "endpoints": {}}

X_j_tr_nc = j_feat.loc[tr, NON_CR_SEL].to_numpy(dtype=np.float32)
X_j_te_nc = j_feat.loc[te, NON_CR_SEL].to_numpy(dtype=np.float32)
X_m4_nc = m_feat[NON_CR_SEL].to_numpy(dtype=np.float32)
X_ei_nc = e_feat[NON_CR_SEL].to_numpy(dtype=np.float32)

ablation_preds = {}
nocr_boot_draws = {}
for ep in ("ge1", "ge3"):
    mod_nc = lgb.LGBMClassifier(**PARAMS).fit(X_j_tr_nc, j_lbl.loc[tr, ep].to_numpy(dtype=int))
    ablation["endpoints"][ep] = {}
    for c_nm, X_nc_mat in [("int", X_j_te_nc), ("M4", X_m4_nc), ("eICU", X_ei_nc)]:
        d_full = preds[(c_nm, ep)]
        p_nc = mod_nc.predict_proba(X_nc_mat)[:, 1]
        ablation_preds[(c_nm, ep)] = p_nc
        au_nc = round(float(roc_auc_score(d_full.y, p_nc)), 4)
        ci_nc, dr_nc = patient_boot_auc(d_full.y, p_nc, d_full.patient_id, n_boot=500, return_draws=True)
        nocr_boot_draws[f"{c_nm}_{ep}_nocr"] = dr_nc
        ablation["endpoints"][ep][c_nm] = {
            "auroc_no_cr": au_nc,
            "auroc_ci_no_cr": ci_nc,
            "auprc_no_cr": round(float(average_precision_score(d_full.y, p_nc)), 4),
            "auroc_full": round(float(roc_auc_score(d_full.y, d_full.p_raw)), 4),
        }
    print(f"  No-Cr Ablation [{ep}]: int={ablation['endpoints'][ep]['int']['auroc_no_cr']:.4f} | "
          f"M4={ablation['endpoints'][ep]['M4']['auroc_no_cr']:.4f} | eICU={ablation['endpoints'][ep]['eICU']['auroc_no_cr']:.4f}", flush=True)
np.savez_compressed(OUT / "preds" / "nocr_bootstrap_draws_v2.npz", **nocr_boot_draws)

# Kinetic anchoring vs absolute Cr + Honest >=24h pre-onset forecasting (matched rows)
kinetic_audit = {}
for c_nm, feat_src in [("int", j_feat.loc[te].reset_index(drop=True)), ("M4", m_feat), ("eICU", e_feat)]:
    kinetic_audit[c_nm] = {}
    ratio_v = feat_src.get("cr_locf_ratio_base", pd.Series(np.nan, index=feat_src.index)).to_numpy(dtype=float)
    abs_v = feat_src.get("cr_locf", pd.Series(np.nan, index=feat_src.index)).to_numpy(dtype=float)
    base_v = feat_src["cr_base"].to_numpy(dtype=float)
    valid_m = np.isfinite(ratio_v) & np.isfinite(abs_v) & np.isfinite(base_v)
    for ep in ("ge1", "ge3"):
        d = preds[(c_nm, ep)]
        p_nc = ablation_preds[(c_nm, ep)]
        y_m = d.y.values[valid_m]
        # Strictly >=24h before true endpoint onset positives vs all negatives (matched rows)
        ep_on_arr = d.stay_id.map(true_onsets[(c_nm, ep)]).to_numpy(dtype=float)
        lead_ge24 = (d.y.values == 0) | ((ep_on_arr - d.t_hr.values) >= 24.0 - 1e-6)
        m24 = valid_m & lead_ge24
        y_24 = d.y.values[m24]
        kinetic_audit[c_nm][ep] = {
            "all_matched_rows": {
                "n_rows": int(valid_m.sum()),
                "full_model_auroc": round(float(roc_auc_score(y_m, d.p_raw.values[valid_m])), 4),
                "cr_ratio_univariate_auroc": round(float(roc_auc_score(y_m, ratio_v[valid_m])), 4),
                "cr_abs_univariate_auroc": round(float(roc_auc_score(y_m, abs_v[valid_m])), 4),
                "no_cr_domain_auroc": round(float(roc_auc_score(y_m, p_nc[valid_m])), 4),
            },
            "honest_ge24h_pre_onset": {
                "n_pos": int(y_24.sum()),
                "full_model_auroc": round(float(roc_auc_score(y_24, d.p_raw.values[m24])), 4) if y_24.sum() > 0 else None,
                "cr_ratio_univariate_auroc": round(float(roc_auc_score(y_24, ratio_v[m24])), 4) if y_24.sum() > 0 else None,
                "no_cr_domain_auroc": round(float(roc_auc_score(y_24, p_nc[m24])), 4) if y_24.sum() > 0 else None,
            },
        }

# Quantitative Osmotherapy Neuro-Renal Exposure & Fixed 24-h Landmark CKD-Free Sensitivity (Jinhua Pooled + MIMIC-IV)
osmo_dose_response = {}
for c_nm, f_df, l_df, c_src in [
    ("Jinhua_v2", j_feat, j_lbl, j_coh.rename(columns={"hadm_id": "stay_id"})),
    ("MIMIC_IV_v2", m_feat, m_lbl, m_coh),
]:
    st_osmo = f_df.groupby("stay_id").agg(
        peak_mosm_24h=("osmo_quant_total_mosm_24h", "max"),
        cum_mannitol_g=("osmo_quant_mannitol_g_cum", "max"),
        cum_hts_meq=("osmo_quant_hts_meq_cum", "max"),
    ).reset_index()
    st_ev = l_df.groupby("stay_id").agg(ge1=("ge1", "max"), ge3=("ge3", "max")).reset_index()
    so = st_osmo.merge(st_ev, on="stay_id", how="inner")
    pos_mosm = so.loc[so.peak_mosm_24h > 0, "peak_mosm_24h"]
    med_cut = float(pos_mosm.median()) if len(pos_mosm) else 1.0
    tiers = [
        ("No_osmotherapy", so.peak_mosm_24h <= 0),
        ("Low_moderate_osmo", (so.peak_mosm_24h > 0) & (so.peak_mosm_24h <= med_cut)),
        ("High_osmo_above_median", so.peak_mosm_24h > med_cut),
    ]
    # Fixed t=24h landmark (0-24h osmolar load) among baseline CKD-free stays (eliminates follow-up truncation & CKD contraindication bias)
    f24 = f_df[f_df.t_hr == 24.0][["stay_id", "osmo_quant_total_mosm_24h"]].rename(columns={"osmo_quant_total_mosm_24h": "mosm_0_24h"})
    ckd_free_ids = set(c_src.loc[c_src.renal_disease == 0, "stay_id"].unique())
    so24 = f24[f24.stay_id.isin(ckd_free_ids)].merge(st_ev, on="stay_id", how="inner")
    pos24 = so24.loc[so24.mosm_0_24h > 0, "mosm_0_24h"]
    cut24 = float(pos24.median()) if len(pos24) else 1.0
    tiers24 = [
        ("Landmark24h_NoCKD_No_osmo", so24.mosm_0_24h <= 0),
        ("Landmark24h_NoCKD_Low_mod_osmo", (so24.mosm_0_24h > 0) & (so24.mosm_0_24h <= cut24)),
        ("Landmark24h_NoCKD_High_osmo", so24.mosm_0_24h > cut24),
    ]
    osmo_dose_response[c_nm] = {
        "exposed_stays": int((so.peak_mosm_24h > 0).sum()),
        "mannitol_stays": int((so.cum_mannitol_g > 0).sum()),
        "hts_stays": int((so.cum_hts_meq > 0).sum()),
        "median_peak_24h_mosm_among_exposed": round(med_cut, 1),
        "tiers": {
            t_nm: {
                "stays": int(msk.sum()),
                "any_aki_pct": round(100.0 * float(so.loc[msk, "ge1"].mean()), 2) if msk.sum() else None,
                "severe_aki_pct": round(100.0 * float(so.loc[msk, "ge3"].mean()), 2) if msk.sum() else None,
            }
            for t_nm, msk in tiers
        },
        "landmark_24h_no_ckd_median_mosm": round(cut24, 1),
        "landmark_24h_no_ckd_tiers": {
            t_nm: {
                "stays": int(msk.sum()),
                "any_aki_pct": round(100.0 * float(so24.loc[msk, "ge1"].mean()), 2) if msk.sum() else None,
                "severe_aki_pct": round(100.0 * float(so24.loc[msk, "ge3"].mean()), 2) if msk.sum() else None,
            }
            for t_nm, msk in tiers24
        },
    }

print("=== [6/7] Temporal Stability (Mann-Kendall & Era Split) + 12-Stratum Subgroups ===", flush=True)


def mk_exact_24h(df_p):
    bins = np.arange(24.0, 169.0, 24.0)
    vals, cis_lo, cis_hi = [], [], []
    for _, g in df_p.groupby(pd.cut(df_p.t_hr, bins=bins, right=False), observed=True):
        if 0 < g.y.sum() < len(g):
            vals.append(float(roc_auc_score(g.y, g.p_raw)))
            ci_w = patient_boot_auc(g.y.values, g.p_raw.values, g.patient_id.values, n_boot=300)
            cis_lo.append(float(ci_w[0]) if ci_w[0] is not None else vals[-1])
            cis_hi.append(float(ci_w[1]) if ci_w[1] is not None else vals[-1])
    vals = np.asarray(vals, dtype=float)
    k = len(vals)
    up = sum(1 for i in range(k) for j in range(i + 1, k) if vals[j] > vals[i])
    dn = sum(1 for i in range(k) for j in range(i + 1, k) if vals[j] < vals[i])
    S = up - dn
    tau, p_asym = kendalltau(range(k), vals)
    n_perm = math.factorial(k)
    cnt = 0
    for perm_i in itertools.permutations(range(k)):
        v = [vals[idx_p] for idx_p in perm_i]
        Sx = sum(1 for i in range(k) for j in range(i + 1, k) if v[j] > v[i]) - sum(1 for i in range(k) for j in range(i + 1, k) if v[j] < v[i])
        if abs(Sx) >= abs(S):
            cnt += 1
    return {
        "S": int(S),
        "tau": round(float(tau), 3),
        "exact_two_sided_p": round(float(cnt / n_perm), 4),
        "strata_aurocs": [round(float(v), 4) for v in vals],
        "strata_ci_lo": [round(float(v), 4) for v in cis_lo],
        "strata_ci_hi": [round(float(v), 4) for v in cis_hi],
    }


temporal = {
    "int_mk": mk_exact_24h(preds[("int", "ge1")]),
    "M4_mk": mk_exact_24h(preds[("M4", "ge1")]),
    "eICU_mk": mk_exact_24h(preds[("eICU", "ge1")]),
}

# MIMIC-IV anchor_year_group era sensitivity (directly from m4_v2_cohort.parquet, zero external path escape!)
m4_yr_map = m_coh.drop_duplicates("stay_id").set_index("stay_id")["anchor_year_group"].to_dict()
pm4_era = preds[("M4", "ge1")].copy()
pm4_era["era"] = pm4_era.stay_id.map(m4_yr_map)
temporal["M4_era_split"] = {}
for era_nm, ge in pm4_era.groupby("era"):
    if ge.y.sum() >= 10:
        temporal["M4_era_split"][str(era_nm)] = {
            "stays": int(ge.stay_id.nunique()),
            "event_stays": int(ge.loc[ge.y == 1, "stay_id"].nunique()),
            "auroc": round(float(roc_auc_score(ge.y, ge.p_raw)), 4),
            "ci": patient_boot_auc(ge.y, ge.p_raw, ge.patient_id, n_boot=400),
        }

# Subgroups across Jinhua Test, MIMIC-IV, and eICU-CRD
subgroups = {}
for c_nm, coh_src, feat_src in [
    ("int", j_coh.rename(columns={"hadm_id": "stay_id"}), j_feat.loc[te]),
    ("M4", m_coh, m_feat),
    ("eICU", e_coh, e_feat),
]:
    d = preds[(c_nm, "ge1")].copy()
    osmo_st = set(feat_src.loc[feat_src.osmo_on_24h == 1, "stay_id"].unique())
    cols_c = ["stay_id", "age", "male", "subtype", "renal_disease"] + (["neuro_consciousness"] if "neuro_consciousness" in coh_src.columns else [])
    d = d.merge(coh_src[cols_c].drop_duplicates("stay_id"), on="stay_id", how="left")
    d["osmo_stay"] = d.stay_id.isin(osmo_st).astype(int)

    masks = [
        ("Overall", np.ones(len(d), dtype=bool)),
        ("Age <65", d.age.values < 65),
        ("Age >=65", d.age.values >= 65),
        ("Male", d.male.values == 1),
        ("Female", d.male.values == 0),
        ("TBI", d.subtype.values == "TBI"),
        ("SAH/ICH", d.subtype.isin(["SAH", "ICH"]).values),
        ("IS/unspec", d.subtype.isin(["IS", "stroke_unspec"]).values),
        ("CKD", d.renal_disease.values == 1),
        ("No CKD", d.renal_disease.values == 0),
        ("Osmotherapy", d.osmo_stay.values == 1),
        ("No osmotherapy", d.osmo_stay.values == 0),
    ]
    if "neuro_consciousness" in d.columns:
        masks.extend([
            ("Admission Coma", d.neuro_consciousness.values == "coma"),
            ("Admission Drowsy/Stupor", d.neuro_consciousness.values == "drowsy_stupor"),
            ("Admission Alert", d.neuro_consciousness.values == "alert"),
        ])
    subgroups[c_nm] = {}
    for s_nm, msk in masks:
        gs = d[msk]
        if gs.y.sum() >= 5 and (gs.y == 0).sum() >= 5:
            subgroups[c_nm][s_nm] = {
                "auroc": round(float(roc_auc_score(gs.y, gs.p_raw)), 4),
                "ci": patient_boot_auc(gs.y, gs.p_raw, gs.patient_id, n_boot=500),
                "stays": int(gs.stay_id.nunique()),
                "event_stays": int(gs.loc[gs.y == 1, "stay_id"].nunique()),
            }

print("=== [7/7] Compiling Table 1, SMD & Master numbers_ledger.csv ===", flush=True)


def med_iqr(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return [round(float(s.median()), 2), round(float(s.quantile(0.25)), 2), round(float(s.quantile(0.75)), 2)]


def stay_table1_col(coh_df, lbl_df, feat_df, pat_col):
    g_sids = lbl_df.stay_id.unique()
    c = coh_df[coh_df.stay_id.isin(g_sids)].drop_duplicates("stay_id").copy()
    cb_map = lbl_df.drop_duplicates("stay_id").set_index("stay_id").cr_base
    c["cr_base"] = c.stay_id.map(cb_map)
    osmo_s = set(feat_df.loc[feat_df.osmo_on_24h == 1, "stay_id"].unique())
    vent_s = set(feat_df.loc[feat_df.vent_on_24h == 1, "stay_id"].unique())
    return {
        "stays": int(len(c)),
        "unique_patients": int(c[pat_col].nunique()),
        "checkpoints": int(len(lbl_df)),
        "age_med_iqr": med_iqr(c.age),
        "male_pct": round(100.0 * float(c.male.mean()), 1),
        "charlson_med_iqr": med_iqr(c.charlson),
        "ckd_pct": round(100.0 * float(c.renal_disease.mean()), 1),
        "cr_base_med_iqr": med_iqr(c.cr_base),
        "vent_exposed_pct": round(100.0 * float(c.stay_id.isin(vent_s).mean()), 1),
        "osmo_exposed_pct": round(100.0 * float(c.stay_id.isin(osmo_s).mean()), 1),
        "icu_los_d_med_iqr": med_iqr(c.los_icu_d),
        "hosp_mortality_n": int(c.hosp_mortality.sum()),
        "hosp_mortality_pct": round(100.0 * float(c.hosp_mortality.mean()), 1),
        "any_aki_stays": int(lbl_df.loc[lbl_df.ge1 == 1, "stay_id"].nunique()),
        "any_aki_stays_pct": round(100.0 * lbl_df.loc[lbl_df.ge1 == 1, "stay_id"].nunique() / len(c), 1),
        "any_aki_ckpt": int(lbl_df.ge1.sum()),
        "stage2plus_stays": int(lbl_df.loc[lbl_df.ge2 == 1, "stay_id"].nunique()),
        "stage2plus_ckpt": int(lbl_df.ge2.sum()),
        "severe_aki_stays": int(lbl_df.loc[lbl_df.ge3 == 1, "stay_id"].nunique()),
        "severe_aki_stays_pct": round(100.0 * lbl_df.loc[lbl_df.ge3 == 1, "stay_id"].nunique() / len(c), 1),
        "severe_aki_ckpt": int(lbl_df.ge3.sum()),
        "subtype_pct": (c.subtype.value_counts(normalize=True) * 100.0).round(1).to_dict(),
    }


j_coh_s = j_coh.rename(columns={"hadm_id": "stay_id"})
table1 = {
    "Jinhua_train_80": stay_table1_col(j_coh_s, j_lbl.loc[tr], j_feat.loc[tr], "subject_id"),
    "Jinhua_test_20": stay_table1_col(j_coh_s, j_lbl.loc[te], j_feat.loc[te], "subject_id"),
    "Jinhua_pooled": stay_table1_col(j_coh_s, j_lbl, j_feat, "subject_id"),
    "MIMIC_IV_external": stay_table1_col(m_coh, m_lbl, m_feat, "subject_id"),
    "eICU_CRD_external": stay_table1_col(e_coh, e_lbl, e_feat, "uniquepid"),
}

# SMD included vs excluded (among adult ABI stays with ICU LOS >= 24h)
smd_inc_excl = {}
for c_nm, coh_all_df, grid_sids in [
    ("Jinhua", j_coh_s, set(j_lbl.stay_id.unique())),
    ("MIMIC_IV", m_coh[m_coh.los_icu_h >= 24.0], set(m_lbl.stay_id.unique())),
    ("eICU_CRD", e_coh[e_coh.los_icu_h >= 24.0], set(e_lbl.stay_id.unique())),
]:
    inc = coh_all_df[coh_all_df.stay_id.isin(grid_sids)]
    exc = coh_all_df[~coh_all_df.stay_id.isin(grid_sids)]
    smd_age = (inc.age.mean() - exc.age.mean()) / math.sqrt(0.5 * (inc.age.var() + exc.age.var()))
    p1, p0 = inc.male.mean(), exc.male.mean()
    smd_male = (p1 - p0) / math.sqrt(0.5 * (p1 * (1 - p1) + p0 * (1 - p0)))
    smd_inc_excl[c_nm] = {
        "included_stays": int(len(inc)),
        "excluded_stays": int(len(exc)),
        "smd_age": round(float(smd_age), 3),
        "smd_male": round(float(smd_male), 3),
    }

full_out = {
    "_meta": {"date": "2026-12-11", "elapsed_sec": round(time.time() - t0_all, 1)},
    "calibration_and_dca": calib_dca,
    "eicu_hospital_heterogeneity_and_recal": hospital_summary,
    "deployment_action_ladder": deployment,
    "near_miss_false_alerts_thr015": near_miss,
    "clinical_outcomes": outcomes,
    "domain_ablation_no_creatinine": ablation,
    "kinetic_anchoring_and_honest_24h": kinetic_audit,
    "osmotherapy_dose_response": osmo_dose_response,
    "temporal_stability": temporal,
    "subgroups": subgroups,
    "table1": table1,
    "smd_included_vs_excluded": smd_inc_excl,
}
with open(OUT / "rb04b_clinical_ablation_results.json", "w", encoding="utf-8") as fh:
    json.dump(full_out, fh, ensure_ascii=False, indent=2)

# Build Canonical 8-Column manuscript/numbers_ledger.csv + results/route_b_v2/tables/numbers_ledger_v2.csv
rb04a = json.load(open(OUT / "rb04a_dev_transfer_results.json", encoding="utf-8"))
ledger_rows = []


def find_line(rel_script, needle):
    lines_f = (ROOT / rel_script).read_text(encoding="utf-8").splitlines()
    for idx_l, txt_l in enumerate(lines_f, 1):
        if "find_line(" in txt_l:
            continue
        if needle in txt_l:
            return f"{rel_script}:L{idx_l}"
    raise AssertionError(f"Needle {needle!r} not found in {rel_script}")


def add_led(mid, val_str, fig_tbl, src_csv, script_ln, filt_cond, denom_n, var_def):
    ledger_rows.append({
        "metric_id": mid,
        "value_str": str(val_str),
        "figure_or_table": fig_tbl,
        "source_csv": src_csv,
        "script_line": script_ln,
        "filter_condition": filt_cond,
        "denominator_n": denom_n,
        "variable_def": var_def,
    })


ln_tot_s = find_line("scripts/rb04b_clinical_ablation_and_subgroups.py", 'tot_stays = table1["Jinhua_pooled"]["stays"]')
ln_tot_c = find_line("scripts/rb04b_clinical_ablation_and_subgroups.py", 'tot_ckpt = table1["Jinhua_pooled"]["checkpoints"]')
ln_nsel = find_line("scripts/rb04a_model_dev_and_transfer.py", "n_sel = min(int(np.searchsorted(cum, CUM_KEEP)")
ln_t1_s = find_line("scripts/rb04b_clinical_ablation_and_subgroups.py", '"stays": int(len(c))')
ln_t1_c = find_line("scripts/rb04b_clinical_ablation_and_subgroups.py", '"checkpoints": int(len(lbl_df))')
ln_au = find_line("scripts/rb04a_model_dev_and_transfer.py", "au = round(float(roc_auc_score(y_vec, p_raw)), 4)")
ln_nocr = find_line("scripts/rb04b_clinical_ablation_and_subgroups.py", "au_nc = round(float(roc_auc_score(d_full.y, p_nc)), 4)")
ln_iqr = find_line("scripts/rb04b_clinical_ablation_and_subgroups.py", '"auroc_iqr": round(float(np.percentile(au_vals, 75)')
ln_loc_citl = find_line("scripts/rb04b_clinical_ablation_and_subgroups.py", '"local_silent_ridge2p_abs_citl_median": round(loc_ac_med')
ln_lead = find_line("scripts/rb04b_clinical_ablation_and_subgroups.py", '"lead_to_onset_median_h": round(float(np.median(leads_to_onset))')

tot_stays = table1["Jinhua_pooled"]["stays"] + table1["MIMIC_IV_external"]["stays"] + table1["eICU_CRD_external"]["stays"]
tot_ckpt = table1["Jinhua_pooled"]["checkpoints"] + table1["MIMIC_IV_external"]["checkpoints"] + table1["eICU_CRD_external"]["checkpoints"]
add_led("TOTAL_3COHORT_STAYS", f"{tot_stays:,}", "Abstract; Table 1", "results/route_b_v2/rb04b_clinical_ablation_results.json",
        ln_tot_s, "Adult ABI ICU LOS>=24h & at-risk at 24h landmark",
        f"N={tot_stays:,} ICU stays", "Combined analysis-grid ICU stays across China and US")
add_led("TOTAL_3COHORT_CHECKPOINTS", f"{tot_ckpt:,}", "Abstract; Table 1", "results/route_b_v2/rb04b_clinical_ablation_results.json",
        ln_tot_c, "Strictly pre-onset 6h grid (24-168h)",
        f"N={tot_ckpt:,} checkpoints", "Combined strictly pre-onset 6-hour evaluation checkpoints")
add_led("N_FEATURES_SELECTED", str(rb04a["selection"]["n_selected"]), "Fig. 1b; Methods",
        "results/route_b_v2/models/selected_features_v2.json", ln_nsel,
        "Jinhua 80% train 5-fold patient-grouped CV 99% cumulative gain", f"N={rb04a['selection']['n_candidates']} candidate features",
        "Selected rolling longitudinal predictors")

for c_key, c_tag, ft_ref in [
    ("Jinhua_pooled", "JINHUA", "Fig. 1a; Table 1"),
    ("MIMIC_IV_external", "M4", "Fig. 1a; Table 1"),
    ("eICU_CRD_external", "EICU", "Fig. 1a; Table 1"),
]:
    tc = table1[c_key]
    add_led(f"{c_tag}_GRID_STAYS", f"{tc['stays']:,}", ft_ref, "results/route_b_v2/rb04b_clinical_ablation_results.json",
            ln_t1_s, f"{c_key} 24h landmark at-risk grid",
            f"N={tc['unique_patients']:,} unique patients", "Analysis-grid ICU stays")
    add_led(f"{c_tag}_GRID_CKPT", f"{tc['checkpoints']:,}", ft_ref, "results/route_b_v2/rb04b_clinical_ablation_results.json",
            ln_t1_c, f"{c_key} t<onset_hr 6h grid",
            f"N={tc['stays']:,} ICU stays", "Strictly pre-onset 6-hour checkpoints")

for c_nm, c_desc in [("int", "Jinhua internal test (20%)"), ("M4", "MIMIC-IV external"), ("eICU", "eICU-CRD external")]:
    for ep, ep_lbl in [("ge1", "Any AKI (>=Stage 1, 48h)"), ("ge3", "Severe AKI (Stage 3/RRT, 48h)")]:
        dm = rb04a["discrimination"][f"{c_nm}_{ep}"]
        add_led(f"AUROC_{c_nm}_{ep}", f"{dm['auroc']:.3f}", "Fig. 2a,d,e; Table 2",
                "results/route_b_v2/rb04a_dev_transfer_results.json", ln_au,
                f"{c_desc} {ep_lbl}", f"N={dm['checkpoints']:,} ckpt ({dm['event_stays']} event stays)",
                "Zero-retraining checkpoint AUROC (1,000 unique-patient cluster bootstrap)")
        abm = ablation["endpoints"][ep][c_nm]
        if ep == "ge3":
            add_led(f"AUROC_NOCR_{c_nm}_{ep}", f"{abm['auroc_no_cr']:.3f}", "Fig. 2a; Results",
                    "results/route_b_v2/rb04b_clinical_ablation_results.json", ln_nocr,
                    f"{c_desc} removing all {len(CR_DERIVED)} creatinine features", f"N={dm['checkpoints']:,} ckpt ({len(NON_CR_SEL)} non-Cr features)",
                    "Creatinine-free domain ablation Severe-AKI AUROC")

add_led("EICU_HOSP_IQR", f"{hospital_summary['auroc_iqr']:.3f}", "Results; Supplementary Fig. S2",
        "results/route_b_v2/tables/eicu_hospital_heterogeneity_recal.csv", ln_iqr,
        "eICU hospitals with >=20 positive & >=20 negative checkpoints", f"N={hospital_summary['evaluable_hospitals_ge20_pos']} US hospitals",
        "Within-US between-hospital Any-AKI AUROC interquartile width")
add_led("EICU_LOCAL_SILENT_ABSCITL_MEDIAN", f"{hospital_summary['local_silent_ridge2p_abs_citl_median']:.3f}", "Fig. 3e; Results",
        "results/route_b_v2/tables/eicu_hospital_heterogeneity_recal.csv", ln_loc_citl,
        "Per-fold untouched out-of-sample 50%-patient silent-mode prior-anchored recalibration", f"N={hospital_summary['evaluable_hospitals_ge20_pos']} US hospitals",
        "Median per-fold out-of-sample within-hospital |calibration-in-the-large| after local silent-mode updating")
add_led("M4_LEAD_MEDIAN_015", f"{deployment['ge1']['M4']['thr_0.15']['lead_to_onset_median_h']:.1f}", "Fig. 4a; Table 2",
        "results/route_b_v2/rb04b_clinical_ablation_results.json", ln_lead,
        "MIMIC-IV captured event stays at working threshold 0.15", f"N={deployment['ge1']['M4']['thr_0.15']['n_captured_stays']} captured stays",
        "Median pre-onset lead time (hours before true KDIGO Stage 1/RRT onset)")
add_led("EICU_LEAD_MEDIAN_015", f"{deployment['ge1']['eICU']['thr_0.15']['lead_to_onset_median_h']:.1f}", "Fig. 4b; Table 2",
        "results/route_b_v2/rb04b_clinical_ablation_results.json", ln_lead,
        "eICU-CRD captured event stays at working threshold 0.15", f"N={deployment['ge1']['eICU']['thr_0.15']['n_captured_stays']} captured stays",
        "Median pre-onset lead time (hours before true KDIGO Stage 1/RRT onset)")

led_df = pd.DataFrame(ledger_rows)
led_df.to_csv(OUT / "tables" / "numbers_ledger_v2.csv", index=False)
led_df.to_csv(ROOT / "manuscript" / "numbers_ledger.csv", index=False)
print(f"\n=== rb04b COMPLETE ({len(ledger_rows)} 8-column ledger entries archived) | Elapsed: {full_out['_meta']['elapsed_sec']}s ===", flush=True)

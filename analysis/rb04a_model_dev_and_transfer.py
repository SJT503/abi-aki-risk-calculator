# -*- coding: utf-8 -*-
"""rb04a_model_dev_and_transfer.py: Route B v2 Model Development, Tournament & Zero-Retraining Transfer.

Protocol (100% leak-free, patient-clustered):
  1. Loads clean v2 matrices for JinhuaNSICU (China), MIMIC-IV v3.1 (US), and eICU-CRD v2.0 (US).
  2. Candidate pool = harmonized 3-cohort features (excludes IDs and osmo_quant_* metadata;
     drops columns that are 100% NaN in Jinhua TRAINING split ONLY).
  3. Deterministic 80/20 patient-level split in JinhuaNSICU (seed=42, zero subject overlap asserted).
  4. Feature selection: 5-fold GroupKFold(by subject_id) strictly inside Jinhua 80% training split,
     LightGBM gain importance, cumulative 99% gain threshold -> SEL features.
  5. Trains frozen Jinhua models for ge1 (Any AKI, 48h), ge2 (>=Stage 2, 48h), ge3 (Severe AKI,
     full KDIGO Stage 3 [Cr Stage 3 U RRT], 48h) + sensitivity models (ge3_cronly, ge1_54h/ge3_54h,
     ge1_24h/72h, fill-0 sensitivity, and Multi-Family Tournament: HistGBDT, L2-LR, Static-4 LR, Enriched-10 LR).
  6. Fits 5-fold patient-grouped OOF two-parameter logistic recalibration layers (A1, B1) and (A3, B3)
     strictly on Jinhua training split (zero test/external dipping).
  7. Evaluates zero-retraining predictions on Jinhua Test (20%), MIMIC-IV External, and eICU-CRD External
     (both full Cr-at-risk grid and UO-filtered sensitivity subset), with 1,000-resample UNIQUE-PATIENT
     cluster bootstrap 95% CIs and paired patient-cluster bootstrap differences.
  8. Archives frozen model objects (frozen_models_v2.pkl + SHA-256 manifest) and prediction parquets.
"""
import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

import os
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))
from gate import gate  # noqa: E402

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
SEED = 42
CUM_KEEP = 0.99
N_BOOT = 1000
PARAMS = dict(
    n_estimators=800,
    learning_rate=0.02,
    num_leaves=127,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1,
    verbose=-1,
)
t0_all = time.time()


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def patient_cluster_boot(y, p, pat_id, n_boot=N_BOOT, seed=SEED):
    """Unique-patient cluster bootstrap for AUROC and AUPRC (eliminates multi-stay pseudo-replication)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pat_id = np.asarray(pat_id)
    uniq, inv = np.unique(pat_id, return_inverse=True)
    # Build fast CSR-like index list per unique patient
    order = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv, minlength=len(uniq))
    splits = np.cumsum(counts)[:-1]
    groups = np.split(order, splits)
    n_u = len(uniq)
    aucs, aprcs = [], []
    for _ in range(n_boot):
        draw = rng.integers(0, n_u, size=n_u)
        ii = np.concatenate([groups[d] for d in draw])
        yi = y[ii]
        if 0 < yi.sum() < len(yi):
            pi = p[ii]
            aucs.append(roc_auc_score(yi, pi))
            aprcs.append(average_precision_score(yi, pi))
    return {
        "auroc_ci": np.percentile(aucs, [2.5, 97.5]).round(4).tolist(),
        "auprc_ci": np.percentile(aprcs, [2.5, 97.5]).round(4).tolist(),
        "n_valid_boot": len(aucs),
        "_aucs": np.asarray(aucs, dtype=np.float32),
    }


def paired_patient_boot(y1, p1, y2, p2, pat_id, n_boot=N_BOOT, seed=SEED):
    """Paired unique-patient cluster bootstrap for AUROC(2) - AUROC(1)."""
    rng = np.random.default_rng(seed)
    y1, p1 = np.asarray(y1, dtype=int), np.asarray(p1, dtype=float)
    y2, p2 = np.asarray(y2, dtype=int), np.asarray(p2, dtype=float)
    pat_id = np.asarray(pat_id)
    uniq, inv = np.unique(pat_id, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv, minlength=len(uniq))
    groups = np.split(order, np.cumsum(counts)[:-1])
    n_u = len(uniq)
    diffs = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_u, size=n_u)
        ii = np.concatenate([groups[d] for d in draw])
        y1i, y2i = y1[ii], y2[ii]
        if 0 < y1i.sum() < len(y1i) and 0 < y2i.sum() < len(y2i):
            diffs.append(roc_auc_score(y2i, p2[ii]) - roc_auc_score(y1i, p1[ii]))
    d_arr = np.asarray(diffs, dtype=float)
    lo, hi = np.percentile(d_arr, [2.5, 97.5])
    p_two = min(1.0, 2.0 * min((d_arr <= 0).mean(), (d_arr >= 0).mean()))
    return {
        "delta_point": round(float(roc_auc_score(y2, p2) - roc_auc_score(y1, p1)), 4),
        "delta_boot_mean": round(float(d_arr.mean()), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(float(p_two), 4),
        "p_floor": round(2.0 / len(d_arr), 4),
        "n_valid": int(len(d_arr)),
        "_draws": d_arr.round(5).tolist(),
    }


print("=== [1/7] Loading Clean v2 Cohorts, Labels & Feature Matrices ===", flush=True)
j_coh = pd.read_parquet(OUT / "jinhua_v2_cohort.parquet")
j_lbl = pd.read_parquet(OUT / "jinhua_v2_grid_labels.parquet")
j_feat = pd.read_parquet(OUT / "jinhua_v2_features.parquet")
assert (j_lbl.stay_id.values == j_feat.stay_id.values).all() and (j_lbl.t_hr.values == j_feat.t_hr.values).all()

m_coh = pd.read_parquet(OUT / "m4_v2_cohort.parquet")
m_lbl = pd.read_parquet(OUT / "m4_v2_grid_labels.parquet")
m_feat = pd.read_parquet(OUT / "m4_v2_features.parquet")
assert (m_lbl.stay_id.values == m_feat.stay_id.values).all() and (m_lbl.t_hr.values == m_feat.t_hr.values).all()

e_coh = pd.read_parquet(OUT / "eicu_v2_cohort.parquet")
e_lbl = pd.read_parquet(OUT / "eicu_v2_grid_labels.parquet")
e_feat = pd.read_parquet(OUT / "eicu_v2_features.parquet")
assert (e_lbl.stay_id.values == e_feat.stay_id.values).all() and (e_lbl.t_hr.values == e_feat.t_hr.values).all()

# Map unique patient identifiers for cluster bootstrap & split
j_sub_map = j_coh.set_index("hadm_id").subject_id.astype(str).to_dict()
m_sub_map = m_coh.set_index("stay_id").subject_id.astype(str).to_dict()
e_sub_map = e_coh.set_index("stay_id").uniquepid.astype(str).to_dict()

j_pat = j_feat.stay_id.map(j_sub_map).values
m_pat = m_feat.stay_id.map(m_sub_map).values
e_pat = e_feat.stay_id.map(e_sub_map).values
assert pd.notna(j_pat).all() and pd.notna(m_pat).all() and pd.notna(e_pat).all()

# Deterministic 80/20 patient-level split in JinhuaNSICU
subjects = np.array(sorted(np.unique(j_pat)))
np.random.seed(SEED)
perm = np.random.permutation(len(subjects))
train_subj = set(subjects[perm[:int(0.8 * len(subjects))]])
tr = np.isin(j_pat, list(train_subj))
te = ~tr
assert len(set(j_pat[tr]) & set(j_pat[te])) == 0, "FATAL: Patient overlap between train and test!"

# Build harmonized candidate pool strictly from Jinhua TRAINING split non-all-NaN columns
META_COLS = {"stay_id", "t_hr"}
CAND_ALL = [c for c in j_feat.columns if c not in META_COLS and not c.startswith("osmo_quant_")]
train_all_nan = [c for c in CAND_ALL if j_feat.loc[tr, c].isna().all()]
CAND = sorted([c for c in CAND_ALL if c not in train_all_nan])

# Align external schemas to CAND (any column absent in M4/eICU added as honest NaN)
for df_ext in (m_feat, e_feat):
    for c in CAND:
        if c not in df_ext.columns:
            df_ext[c] = np.nan

print(f"  Jinhua split: train {tr.sum():,} ckpt ({len(train_subj)} patients) | test {te.sum():,} ckpt ({len(subjects)-len(train_subj)} patients)", flush=True)
print(f"  Candidate feature pool: {len(CAND)} features (dropped {len(train_all_nan)} all-NaN in train)", flush=True)

print("=== [2/7] 5-Fold Patient-Grouped CV Feature Selection (Train Only, 99% Cumulative Gain) ===", flush=True)
Xtr_cand = j_feat.loc[tr, CAND].to_numpy(dtype=np.float32)
ytr_ge1 = j_lbl.loc[tr, "ge1"].to_numpy(dtype=int)
grp_tr = j_pat[tr]

acc_imp = np.zeros(len(CAND), dtype=float)
gkf = GroupKFold(n_splits=5)
for fold_i, (ia, ib) in enumerate(gkf.split(Xtr_cand, ytr_ge1, grp_tr), 1):
    m_sel = lgb.LGBMClassifier(**{**PARAMS, "importance_type": "gain"})
    m_sel.fit(Xtr_cand[ia], ytr_ge1[ia])
    imp = m_sel.feature_importances_.astype(float)
    acc_imp += imp / max(imp.sum(), 1e-12)
    print(f"    CV selection fold {fold_i}/5 done", flush=True)

imp_mean = acc_imp / 5.0
order = np.argsort(imp_mean)[::-1]
cum = np.cumsum(imp_mean[order]) / imp_mean.sum()
sel_curve = {f"{p:.1%}": int(np.searchsorted(cum, p) + 1) for p in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999)}
n_sel = min(int(np.searchsorted(cum, CUM_KEEP) + 1), len(CAND))
SEL = [CAND[i] for i in order[:n_sel]]
feat_gain_ranking = [{"rank": rank_i + 1, "feature": CAND[idx_i], "mean_gain_share": round(float(imp_mean[idx_i]), 6)}
                     for rank_i, idx_i in enumerate(order[:n_sel])]
print(f"  Selected {len(SEL)} features from {len(CAND)} candidates (curve: {sel_curve})", flush=True)

with open(OUT / "models" / "selected_features_v2.json", "w", encoding="utf-8") as fh:
    json.dump({"n_candidates": len(CAND), "n_selected": len(SEL), "curve": sel_curve,
               "selected_features": SEL, "ranking": feat_gain_ranking}, fh, indent=2)

print("=== [3/7] Training Endpoint LightGBM Models & OOF Two-Parameter Recalibration Layers ===", flush=True)
X_j_tr = j_feat.loc[tr, SEL].to_numpy(dtype=np.float32)
X_j_te = j_feat.loc[te, SEL].to_numpy(dtype=np.float32)
X_m4 = m_feat[SEL].to_numpy(dtype=np.float32)
X_ei = e_feat[SEL].to_numpy(dtype=np.float32)

models = {}
for ep in ("ge1", "ge2", "ge3", "ge3_cronly", "ge1_24h", "ge3_24h", "ge1_54h", "ge3_54h", "ge1_72h", "ge3_72h"):
    y_ep = j_lbl.loc[tr, ep].to_numpy(dtype=int)
    mod = lgb.LGBMClassifier(**PARAMS)
    mod.fit(X_j_tr, y_ep)
    models[ep] = mod

# Patient-grouped 5-fold OOF two-parameter logistic recalibration on Jinhua train split for ge1 & ge3
recal_layers = {}
for ep in ("ge1", "ge2", "ge3"):
    y_ep = j_lbl.loc[tr, ep].to_numpy(dtype=int)
    oof_p = np.zeros(len(y_ep), dtype=float)
    for ia, ib in gkf.split(X_j_tr, y_ep, grp_tr):
        m_oof = lgb.LGBMClassifier(**PARAMS)
        m_oof.fit(X_j_tr[ia], y_ep[ia])
        oof_p[ib] = m_oof.predict_proba(X_j_tr[ib])[:, 1]
    cal_lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(oof_p).reshape(-1, 1), y_ep)
    recal_layers[ep] = {
        "a": float(cal_lr.intercept_[0]),
        "b": float(cal_lr.coef_[0][0]),
        "oof_auroc": round(float(roc_auc_score(y_ep, oof_p)), 4),
        "oof_pos_ckpt": int(y_ep.sum()),
    }
    print(f"  OOF layer [{ep}]: a={recal_layers[ep]['a']:.6f}, b={recal_layers[ep]['b']:.6f}, OOF AUROC={recal_layers[ep]['oof_auroc']}", flush=True)

print("=== [4/7] Scoring All Three Cohorts & Running Unique-Patient Cluster Bootstraps ===", flush=True)
COHORT_PACKS = {
    "int": (X_j_te, j_lbl.loc[te].reset_index(drop=True), j_pat[te]),
    "M4": (X_m4, m_lbl, m_pat),
    "eICU": (X_ei, e_lbl, e_pat),
}

preds_dict = {}
disc = {}
single_boot_draws = {}
for c_nm, (X_mat, lbl_df, pat_arr) in COHORT_PACKS.items():
    for ep in ("ge1", "ge2", "ge3", "ge3_cronly", "ge1_24h", "ge3_24h", "ge1_54h", "ge3_54h", "ge1_72h", "ge3_72h"):
        p_raw = models[ep].predict_proba(X_mat)[:, 1]
        y_vec = lbl_df[ep].to_numpy(dtype=int)
        base_ep = "ge3" if ep.startswith("ge3") else ("ge2" if ep.startswith("ge2") else "ge1")
        lay = recal_layers[base_ep]
        p_rec = sigmoid(lay["a"] + lay["b"] * logit(p_raw))

        if ep in ("ge1", "ge2", "ge3"):
            df_p = pd.DataFrame({
                "stay_id": lbl_df.stay_id.values,
                "patient_id": pat_arr,
                "t_hr": lbl_df.t_hr.values,
                "onset_hr": lbl_df.onset_hr.values,
                "y": y_vec,
                "p_raw": p_raw,
                "p_rec": p_rec,
            })
            if "uo_prev24_flag" in lbl_df.columns:
                df_p["uo_prev24_flag"] = lbl_df.uo_prev24_flag.values
            df_p.to_parquet(OUT / "preds" / f"preds_{c_nm}_{ep}.parquet", index=False)
            preds_dict[(c_nm, ep)] = df_p

        au = round(float(roc_auc_score(y_vec, p_raw)), 4)
        ap = round(float(average_precision_score(y_vec, p_raw)), 4)
        prev = float(y_vec.mean())
        boot_n = N_BOOT if ep in ("ge1", "ge2", "ge3") else 400
        bt = patient_cluster_boot(y_vec, p_raw, pat_arr, n_boot=boot_n)
        if ep in ("ge1", "ge2", "ge3"):
            single_boot_draws[f"{c_nm}_{ep}"] = bt["_aucs"]
        disc[f"{c_nm}_{ep}"] = {
            "auroc": au,
            "auroc_ci": bt["auroc_ci"],
            "auprc": ap,
            "auprc_ci": bt["auprc_ci"],
            "prevalence": round(prev, 5),
            "auprc_fold_over_prev": round(ap / max(prev, 1e-9), 2),
            "checkpoints": int(len(y_vec)),
            "pos_ckpt": int(y_vec.sum()),
            "stays": int(lbl_df.stay_id.nunique()),
            "patients": int(len(np.unique(pat_arr))),
            "event_stays": int(lbl_df.loc[y_vec == 1, "stay_id"].nunique()),
        }
        if ep in ("ge1", "ge2", "ge3"):
            print(f"  [{c_nm:4s} {ep}]: AUROC={au:.4f} {bt['auroc_ci']} | AUPRC={ap:.4f} ({ap/max(prev,1e-9):.1f}x) | event_stays={disc[f'{c_nm}_{ep}']['event_stays']}", flush=True)

    # UO-filtered external sensitivity (excluding stays with prevalent 0-24h oliguria in M4/eICU)
    if c_nm in ("M4", "eICU"):
        msk_uo = (lbl_df.uo_prev24_flag.values == 0)
        for ep in ("ge1", "ge3"):
            p_sub = preds_dict[(c_nm, ep)].p_raw.values[msk_uo]
            y_sub = lbl_df[ep].to_numpy(dtype=int)[msk_uo]
            pat_sub = pat_arr[msk_uo]
            bt_u = patient_cluster_boot(y_sub, p_sub, pat_sub, n_boot=500)
            disc[f"{c_nm}_{ep}_uo_excl_sens"] = {
                "auroc": round(float(roc_auc_score(y_sub, p_sub)), 4),
                "auroc_ci": bt_u["auroc_ci"],
                "auprc": round(float(average_precision_score(y_sub, p_sub)), 4),
                "stays": int(lbl_df.loc[msk_uo, "stay_id"].nunique()),
                "checkpoints": int(msk_uo.sum()),
                "event_stays": int(lbl_df.loc[msk_uo & (lbl_df[ep] == 1), "stay_id"].nunique()),
            }
np.savez_compressed(OUT / "preds" / "single_bootstrap_draws_v2.npz", **single_boot_draws)

print("=== [5/7] Multi-Model Architecture & Clinical Comparator Tournament ===", flush=True)
STATIC4 = [c for c in ("age", "male", "charlson", "cr_base") if c in CAND]
RICH10 = [c for c in ("age", "male", "charlson", "cr_base", "hr_rate_locf", "sbp_locf",
                      "mbp_locf", "rr_locf", "spo2_locf", "temp_c_locf") if c in CAND]

comp_models = {
    "Static4_LR": (STATIC4, Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                      ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED))])),
    "Enriched10_LR": (RICH10, Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                        ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED))])),
    "Full_Penalized_LR": (SEL, Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                         ("lr", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED))])),
    "HistGBDT": (SEL, HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_leaf_nodes=63,
                                                     class_weight="balanced", random_state=SEED)),
}

tournament = {}
comp_preds = {}
for m_name, (cols_m, clf) in comp_models.items():
    clf.fit(j_feat.loc[tr, cols_m].to_numpy(dtype=np.float32), ytr_ge1)
    tournament[m_name] = {}
    for c_nm, (df_f, lbl_df, pat_arr) in [("int", (j_feat.loc[te], j_lbl.loc[te], j_pat[te])),
                                          ("M4", (m_feat, m_lbl, m_pat)),
                                          ("eICU", (e_feat, e_lbl, e_pat))]:
        pm = clf.predict_proba(df_f[cols_m].to_numpy(dtype=np.float32))[:, 1]
        ym = lbl_df["ge1"].to_numpy(dtype=int)
        comp_preds[(m_name, c_nm)] = pm
        bt_m = patient_cluster_boot(ym, pm, pat_arr, n_boot=500)
        tournament[m_name][c_nm] = {
            "auroc": round(float(roc_auc_score(ym, pm)), 4),
            "auroc_ci": bt_m["auroc_ci"],
            "auprc": round(float(average_precision_score(ym, pm)), 4),
        }
    print(f"  Comparator [{m_name:18s}]: int={tournament[m_name]['int']['auroc']:.4f} | M4={tournament[m_name]['M4']['auroc']:.4f} | eICU={tournament[m_name]['eICU']['auroc']:.4f}", flush=True)

print("=== [6/7] Paired Patient-Cluster Bootstrap Comparisons & Single-Model Severity Gradient ===", flush=True)
paired = {}
paired_draws = {}
for c_nm in ("int", "M4", "eICU"):
    d1, d2, d3 = preds_dict[(c_nm, "ge1")], preds_dict[(c_nm, "ge2")], preds_dict[(c_nm, "ge3")]
    for k_p, res_p in [
        (f"{c_nm}_ge2_minus_ge1", paired_patient_boot(d1.y, d1.p_raw, d2.y, d2.p_raw, d1.patient_id)),
        (f"{c_nm}_ge3_minus_ge1", paired_patient_boot(d1.y, d1.p_raw, d3.y, d3.p_raw, d1.patient_id)),
        (f"{c_nm}_ge3_minus_ge2", paired_patient_boot(d2.y, d2.p_raw, d3.y, d3.p_raw, d2.patient_id)),
        (f"{c_nm}_lgbm_minus_static4", paired_patient_boot(d1.y, comp_preds[("Static4_LR", c_nm)], d1.y, d1.p_raw, d1.patient_id)),
        (f"{c_nm}_lgbm_minus_enriched10", paired_patient_boot(d1.y, comp_preds[("Enriched10_LR", c_nm)], d1.y, d1.p_raw, d1.patient_id)),
    ]:
        paired_draws[k_p] = np.asarray(res_p.pop("_draws"), dtype=np.float32)
        paired[k_p] = res_p
np.savez_compressed(OUT / "preds" / "paired_bootstrap_draws_v2.npz", **paired_draws)

# Single Any-AKI model evaluated across event severity strata vs event-free checkpoints
sev_gradient = {}
for c_nm in ("int", "M4", "eICU"):
    d1 = preds_dict[(c_nm, "ge1")].copy()
    d1["ge3"] = preds_dict[(c_nm, "ge3")].y.values
    neg = d1[d1.y == 0]
    sev_gradient[c_nm] = {}
    for tier_nm, msk in [("all_aki", d1.y == 1), ("stage1_2_only", (d1.y == 1) & (d1.ge3 == 0)), ("stage3", d1.ge3 == 1)]:
        pos = d1[msk]
        comb_y = np.concatenate([np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)])
        comb_p = np.concatenate([pos.p_raw.values, neg.p_raw.values])
        comb_pat = np.concatenate([pos.patient_id.values, neg.patient_id.values])
        bt_g = patient_cluster_boot(comb_y, comb_p, comb_pat, n_boot=500)
        sev_gradient[c_nm][tier_nm] = {
            "auroc": round(float(roc_auc_score(comb_y, comb_p)), 4),
            "auroc_ci": bt_g["auroc_ci"],
            "pos_ckpt": int(len(pos)),
            "event_stays": int(pos.stay_id.nunique()),
        }

# Zero-imputation vs Fill-0 sensitivity & Full-Jinhua refit sensitivity
sm5_sens = {"fill0": {}, "full_jinhua_refit": {}}
X_tr0 = np.nan_to_num(X_j_tr, nan=0.0)
X_te0 = np.nan_to_num(X_j_te, nan=0.0)
X_m40 = np.nan_to_num(X_m4, nan=0.0)
X_ei0 = np.nan_to_num(X_ei, nan=0.0)
X_j_all = j_feat[SEL].to_numpy(dtype=np.float32)
for ep in ("ge1", "ge3"):
    m0 = lgb.LGBMClassifier(**PARAMS).fit(X_tr0, j_lbl.loc[tr, ep].to_numpy(dtype=int))
    sm5_sens["fill0"][ep] = {
        "int": round(float(roc_auc_score(j_lbl.loc[te, ep].values, m0.predict_proba(X_te0)[:, 1])), 4),
        "M4": round(float(roc_auc_score(m_lbl[ep].values, m0.predict_proba(X_m40)[:, 1])), 4),
        "eICU": round(float(roc_auc_score(e_lbl[ep].values, m0.predict_proba(X_ei0)[:, 1])), 4),
    }
    m_full = lgb.LGBMClassifier(**PARAMS).fit(X_j_all, j_lbl[ep].to_numpy(dtype=int))
    sm5_sens["full_jinhua_refit"][ep] = {
        "M4": round(float(roc_auc_score(m_lbl[ep].values, m_full.predict_proba(X_m4)[:, 1])), 4),
        "eICU": round(float(roc_auc_score(e_lbl[ep].values, m_full.predict_proba(X_ei)[:, 1])), 4),
    }

print("=== [7/7] Computing TreeSHAP (ge1 & ge3) & Archiving Frozen Models ===", flush=True)
rng_sh = np.random.default_rng(SEED)
sh_idx = rng_sh.choice(np.where(te)[0], size=min(4000, int(te.sum())), replace=False)
X_shap_df = j_feat.iloc[sh_idx][SEL].copy()

shap_summary = {}
for ep in ("ge1", "ge3"):
    sv = shap.TreeExplainer(models[ep]).shap_values(X_shap_df.to_numpy(dtype=np.float32), check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1]
    shap_summary[ep] = [{"rank": r_i + 1, "feature": SEL[idx_i], "mean_abs_shap": round(float(mean_abs[idx_i]), 5)}
                        for r_i, idx_i in enumerate(top_idx[:25])]
    pd.DataFrame(sv, columns=SEL).assign(stay_id=j_feat.iloc[sh_idx].stay_id.values).to_parquet(
        OUT / "preds" / f"shap_values_{ep}.parquet", index=False
    )
X_shap_df.assign(stay_id=j_feat.iloc[sh_idx].stay_id.values).to_parquet(OUT / "preds" / "shap_X_internal_test.parquet", index=False)

bundle = {
    "protocol": "Paper 1.0 Route B v2 Frozen Transnational ABI-AKI Rolling Models",
    "date": "2026-12-11",
    "seed": SEED,
    "hyperparameters": PARAMS,
    "selected_features": SEL,
    "recalibration_layers": recal_layers,
    "models": {k: models[k] for k in ("ge1", "ge2", "ge3")},
}
pkl_path = OUT / "models" / "frozen_models_v2.pkl"
with open(pkl_path, "wb") as fh:
    pickle.dump(bundle, fh)
sha256_pkl = hashlib.sha256(pkl_path.read_bytes()).hexdigest()

eppp = {
    "n_selected_features": len(SEL),
    "ge1_train_pos_ckpt": int(j_lbl.loc[tr, "ge1"].sum()),
    "ge1_train_event_patients": int(len(np.unique(j_pat[tr & (j_lbl.ge1.values == 1)]))),
    "ge1_eppp_ckpt": round(float(j_lbl.loc[tr, "ge1"].sum()) / len(SEL), 2),
    "ge1_eppp_patient": round(float(len(np.unique(j_pat[tr & (j_lbl.ge1.values == 1)]))) / len(SEL), 2),
    "ge3_train_pos_ckpt": int(j_lbl.loc[tr, "ge3"].sum()),
    "ge3_train_event_patients": int(len(np.unique(j_pat[tr & (j_lbl.ge3.values == 1)]))),
}

res_out = {
    "_meta": {
        "date": "2026-12-11",
        "elapsed_sec": round(time.time() - t0_all, 1),
        "frozen_models_pkl": str(pkl_path),
        "frozen_models_sha256": sha256_pkl,
        "bootstrap": f"Unique-patient cluster bootstrap (B={N_BOOT}, seed={SEED})",
        "horizon_primary": "(t, t + 48.0 h] strictly pre-onset (0% definitional circularity)",
    },
    "selection": {"n_candidates": len(CAND), "n_selected": len(SEL), "curve": sel_curve, "eppp": eppp},
    "recalibration_layers": recal_layers,
    "discrimination": disc,
    "paired_comparisons": paired,
    "severity_gradient_single_model": sev_gradient,
    "model_tournament_ge1": tournament,
    "sm5_sensitivity": sm5_sens,
    "shap_top25": shap_summary,
}
with open(OUT / "rb04a_dev_transfer_results.json", "w", encoding="utf-8") as fh:
    json.dump(res_out, fh, ensure_ascii=False, indent=2)

print("\n=== rb04a COMPLETE ===", flush=True)
print(f"  Frozen bundle SHA-256: {sha256_pkl[:16]}... | Elapsed: {res_out['_meta']['elapsed_sec']}s", flush=True)

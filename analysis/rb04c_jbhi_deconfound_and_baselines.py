from gate import gate, gpu_gate, canary_gate, retry_limit  # noqa: E402,F401
# -*- coding: utf-8 -*-
"""rb04c_jbhi_deconfound_and_baselines.py: Orthogonal Missingness, Neural Sequential Baselines & CKD Deconfounding for IEEE JBHI.

Strictly non-destructive supplement (0% modification to frozen_models_v2.pkl or existing v2 Parquets):
  1. Verifies SHA-256 integrity of frozen_models_v2.pkl (7c56762a0e8e7042...) and exact 80/20 Jinhua patient split (seed=42).
  2. Expands the Any-AKI (ge1) Architecture Tournament on the identical 236-feature schema and 80% Jinhua dev split:
     - Missingness_Indicator_LR: L2-penalized logistic regression on [StandardScaler(MedianImputed_X), BinaryMissingMask_M] (472 inputs; isolates missingness indicator effect vs Full_Penalized_LR).
     - Mask_MLP_Neural: 2-hidden-layer ReLU multilayer perceptron (472 -> 128 -> 64 -> 1, Dropout 0.30, AdamW, patient-grouped early stopping strictly inside Jinhua 80% dev split).
     - Mask_GRU_Sequential: Causal 1-layer Gated Recurrent Unit sequential neural network (hidden_dim=64, Dropout 0.30) operating forward over each stay's ordered 6-h trajectory [x_t, m_t], early-stopped strictly inside Jinhua 80% dev split.
  3. Evaluates Severe-AKI (ge3) discrimination & AUPRC lift stratified by pre-existing CKD (renal_disease == 0 vs 1) across Jinhua Holdout, MIMIC-IV, and eICU-CRD to deconfound baseline CKD prevalence differences.
  4. Summarizes capacity-stratified silent-mode hospital updating (>=20 vs <20 local AKI event stays, plus capacity-gated deployment policy across all 57 evaluable US hospitals).
"""
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
OUT = ROOT / "results" / "route_b_v2"
SEED = 42
N_BOOT = 500

gate(__file__)


def set_all_seeds(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def patient_cluster_boot(y, p, pat_id, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pat_id = np.asarray(pat_id)
    uniq, inv = np.unique(pat_id, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    counts = np.bincount(inv, minlength=len(uniq))
    groups = np.split(order, np.cumsum(counts)[:-1])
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
        "n_valid_boot": int(len(aucs)),
    }


def paired_patient_boot(y, p_base, p_lgbm, pat_id, n_boot=N_BOOT, seed=SEED):
    """Paired unique-patient cluster bootstrap for AUROC(LightGBM) - AUROC(Comparator)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    p_base = np.asarray(p_base, dtype=float)
    p_lgbm = np.asarray(p_lgbm, dtype=float)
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
        yi = y[ii]
        if 0 < yi.sum() < len(yi):
            diffs.append(roc_auc_score(yi, p_lgbm[ii]) - roc_auc_score(yi, p_base[ii]))
    d_arr = np.asarray(diffs, dtype=float)
    lo, hi = np.percentile(d_arr, [2.5, 97.5])
    p_two = min(1.0, 2.0 * min((d_arr <= 0).mean(), (d_arr >= 0).mean()))
    return {
        "delta_point": round(float(roc_auc_score(y, p_lgbm) - roc_auc_score(y, p_base)), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(float(p_two), 4),
        "p_floor": round(2.0 / len(d_arr), 4),
    }


class MaskMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CausalMaskGRU(nn.Module):
    def __init__(self, in_dim, hidden_dim=64):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True, bidirectional=False)
        self.drop = nn.Dropout(0.30)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq):
        # Strictly causal unidirectional forward pass: h_t depends ONLY on steps <= t
        out, _ = self.gru(self.in_norm(x_seq))
        return self.head(self.drop(out)).squeeze(-1)


def build_stay_sequences(df_meta, X_mat, y_arr=None):
    """Group ordered 6-h checkpoints by stay_id (sorted strictly by t_hr) for causal GRU evaluation."""
    tmp = pd.DataFrame({
        "orig_idx": np.arange(len(df_meta), dtype=np.int64),
        "stay_id": df_meta["stay_id"].values,
        "t_hr": df_meta["t_hr"].values,
    })
    tmp_sorted = tmp.sort_values(["stay_id", "t_hr"], kind="mergesort")
    orig_order = tmp_sorted["orig_idx"].to_numpy()
    stays = tmp_sorted["stay_id"].to_numpy()
    _, start_idx, counts = np.unique(stays, return_index=True, return_counts=True)
    # Re-sort start_idx so chunks match tmp_sorted order
    sort_st = np.argsort(start_idx)
    start_idx = start_idx[sort_st]
    counts = counts[sort_st]

    seqs_x, seqs_y, seqs_orig = [], [], []
    for s_i, c_i in zip(start_idx, counts):
        idx_slice = orig_order[s_i:s_i + c_i]
        # Verify strictly increasing t_hr inside stay
        t_vals = df_meta["t_hr"].values[idx_slice]
        assert np.all(np.diff(t_vals) > 0), "FATAL: Non-monotonic t_hr inside stay!"
        seqs_x.append(X_mat[idx_slice])
        seqs_orig.append(idx_slice)
        if y_arr is not None:
            seqs_y.append(y_arr[idx_slice])
    return seqs_x, seqs_y, seqs_orig


def predict_gru_flat(model, seqs_x, seqs_orig, n_total, batch_stays=256):
    model.eval()
    preds_flat = np.zeros(n_total, dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(seqs_x), batch_stays):
            b_x = seqs_x[i:i + batch_stays]
            b_idx = seqs_orig[i:i + batch_stays]
            lens = [len(arr) for arr in b_x]
            max_l = max(lens)
            feat_d = b_x[0].shape[1]
            pad_x = np.zeros((len(b_x), max_l, feat_d), dtype=np.float32)
            for j, arr in enumerate(b_x):
                pad_x[j, :len(arr), :] = arr
            logits = model(torch.from_numpy(pad_x))
            probs = torch.sigmoid(logits).numpy()
            for j, orig_ii in enumerate(b_idx):
                preds_flat[orig_ii] = probs[j, :len(orig_ii)]
    return preds_flat


@retry_limit(2)
def main():
    t0 = time.time()
    set_all_seeds(SEED)

    # 1. Verify frozen model bundle integrity
    pkl_path = OUT / "models" / "frozen_models_v2.pkl"
    sha_actual = hashlib.sha256(pkl_path.read_bytes()).hexdigest()
    rb04a_json = json.loads((OUT / "rb04a_dev_transfer_results.json").read_text(encoding="utf-8"))
    assert sha_actual == rb04a_json["_meta"]["frozen_models_sha256"], "FATAL: frozen_models_v2.pkl SHA-256 mismatch!"
    SEL = json.loads((OUT / "models" / "selected_features_v2.json").read_text(encoding="utf-8"))["selected_features"]
    assert len(SEL) == 236, f"Expected 236 selected features, got {len(SEL)}"
    print(f"[1/4] Verified frozen_models_v2.pkl SHA-256 ({sha_actual[:16]}...) & {len(SEL)} selected features.", flush=True)

    # Load cohorts, labels, features, and locked predictions
    j_coh = pd.read_parquet(OUT / "jinhua_v2_cohort.parquet")
    j_lbl = pd.read_parquet(OUT / "jinhua_v2_grid_labels.parquet")
    j_feat = pd.read_parquet(OUT / "jinhua_v2_features.parquet")

    m_coh = pd.read_parquet(OUT / "m4_v2_cohort.parquet")
    m_lbl = pd.read_parquet(OUT / "m4_v2_grid_labels.parquet")
    m_feat = pd.read_parquet(OUT / "m4_v2_features.parquet")

    e_coh = pd.read_parquet(OUT / "eicu_v2_cohort.parquet")
    e_lbl = pd.read_parquet(OUT / "eicu_v2_grid_labels.parquet")
    e_feat = pd.read_parquet(OUT / "eicu_v2_features.parquet")

    for df_ext in (m_feat, e_feat):
        for c in SEL:
            if c not in df_ext.columns:
                df_ext[c] = np.nan

    j_pat = j_feat.stay_id.map(j_coh.set_index("hadm_id").subject_id.astype(str).to_dict()).values
    m_pat = m_feat.stay_id.map(m_coh.set_index("stay_id").subject_id.astype(str).to_dict()).values
    e_pat = e_feat.stay_id.map(e_coh.set_index("stay_id").uniquepid.astype(str).to_dict()).values

    subjects = np.array(sorted(np.unique(j_pat)))
    np.random.seed(SEED)
    perm = np.random.permutation(len(subjects))
    train_subj_arr = subjects[perm[:int(0.8 * len(subjects))]]
    train_subj = set(train_subj_arr)
    tr = np.isin(j_pat, list(train_subj))
    te = ~tr
    assert int(tr.sum()) == 52293 and int(te.sum()) == 13197, "FATAL: Jinhua split mismatch!"

    # Canary verification
    canary_gate(lambda: len(SEL) == 236 and len(train_subj) == 3388, "rb04c split & schema canary")

    # Build [StandardScaler(MedianImputed_X), BinaryMissingMask_M] strictly fitted on Jinhua 80% dev split
    X_tr_raw = j_feat.loc[tr, SEL].to_numpy(dtype=np.float32)
    X_te_raw = j_feat.loc[te, SEL].to_numpy(dtype=np.float32)
    X_m4_raw = m_feat[SEL].to_numpy(dtype=np.float32)
    X_ei_raw = e_feat[SEL].to_numpy(dtype=np.float32)

    M_tr = np.isnan(X_tr_raw).astype(np.float32)
    M_te = np.isnan(X_te_raw).astype(np.float32)
    M_m4 = np.isnan(X_m4_raw).astype(np.float32)
    M_ei = np.isnan(X_ei_raw).astype(np.float32)

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(imp.fit_transform(X_tr_raw)).astype(np.float32)
    X_te_sc = sc.transform(imp.transform(X_te_raw)).astype(np.float32)
    X_m4_sc = sc.transform(imp.transform(X_m4_raw)).astype(np.float32)
    X_ei_sc = sc.transform(imp.transform(X_ei_raw)).astype(np.float32)

    # Unclipped concatenation for exact apples-to-apples Missingness_Indicator_LR vs Full_Penalized_LR
    XM_tr_lr = np.hstack([X_tr_sc, M_tr])
    XM_te_lr = np.hstack([X_te_sc, M_te])
    XM_m4_lr = np.hstack([X_m4_sc, M_m4])
    XM_ei_lr = np.hstack([X_ei_sc, M_ei])

    # Winsorized z-scores [-10, 10] + binary mask for stabilized neural network comparators (Mask-MLP & Causal Mask-GRU)
    XM_tr_nn = np.hstack([np.clip(X_tr_sc, -10.0, 10.0), M_tr])
    XM_te_nn = np.hstack([np.clip(X_te_sc, -10.0, 10.0), M_te])
    XM_m4_nn = np.hstack([np.clip(X_m4_sc, -10.0, 10.0), M_m4])
    XM_ei_nn = np.hstack([np.clip(X_ei_sc, -10.0, 10.0), M_ei])

    y_tr = j_lbl.loc[tr, "ge1"].to_numpy(dtype=int)
    y_te = j_lbl.loc[te, "ge1"].to_numpy(dtype=int)
    y_m4 = m_lbl["ge1"].to_numpy(dtype=int)
    y_ei = e_lbl["ge1"].to_numpy(dtype=int)

    # 2A. Fit Missingness_Indicator_LR (exact match to Full_Penalized_LR C=0.1, balanced)
    print("[2/4] Fitting Missingness_Indicator_LR, Mask_MLP_Neural, and Causal Mask_GRU_Sequential...", flush=True)
    clf_mlr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf_mlr.fit(XM_tr_lr, y_tr)
    p_mlr = {
        "int": clf_mlr.predict_proba(XM_te_lr)[:, 1],
        "M4": clf_mlr.predict_proba(XM_m4_lr)[:, 1],
        "eICU": clf_mlr.predict_proba(XM_ei_lr)[:, 1],
    }

    # Patient-grouped 85/15 inner train/val split strictly inside the 3,388 Jinhua training patients for neural early stopping
    rng_inner = np.random.default_rng(SEED)
    inner_perm = rng_inner.permutation(len(train_subj_arr))
    val_subj_inner = set(train_subj_arr[inner_perm[:int(0.15 * len(train_subj_arr))]])
    is_val_in = np.isin(j_pat[tr], list(val_subj_inner))
    is_fit_in = ~is_val_in
    pos_weight_val = float((y_tr[is_fit_in] == 0).sum()) / max(float((y_tr[is_fit_in] == 1).sum()), 1.0)

    # 2B. Fit Mask_MLP_Neural
    set_all_seeds(SEED)
    mlp = MaskMLP(XM_tr_nn.shape[1])
    opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
    crit_mlp = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_val, dtype=torch.float32))
    X_fit_t = torch.from_numpy(XM_tr_nn[is_fit_in])
    y_fit_t = torch.from_numpy(y_tr[is_fit_in].astype(np.float32))
    X_val_t = torch.from_numpy(XM_tr_nn[is_val_in])
    y_val_np = y_tr[is_val_in]

    best_mlp_auc, best_mlp_state, wait_mlp = -1.0, None, 0
    batch_sz = 512
    for epoch in range(45):
        mlp.train()
        idx_perm = torch.randperm(len(X_fit_t))
        for b0 in range(0, len(X_fit_t), batch_sz):
            bi = idx_perm[b0:b0 + batch_sz]
            opt_mlp.zero_grad()
            loss = crit_mlp(mlp(X_fit_t[bi]), y_fit_t[bi])
            loss.backward()
            opt_mlp.step()
        mlp.eval()
        with torch.no_grad():
            val_p = torch.sigmoid(mlp(X_val_t)).numpy()
        val_auc = float(roc_auc_score(y_val_np, val_p))
        if val_auc > best_mlp_auc + 1e-4:
            best_mlp_auc = val_auc
            best_mlp_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}
            wait_mlp = 0
        else:
            wait_mlp += 1
            if wait_mlp >= 7:
                break
    mlp.load_state_dict(best_mlp_state)
    mlp.eval()
    with torch.no_grad():
        p_mlp = {
            "int": torch.sigmoid(mlp(torch.from_numpy(XM_te_nn))).numpy(),
            "M4": torch.sigmoid(mlp(torch.from_numpy(XM_m4_nn))).numpy(),
            "eICU": torch.sigmoid(mlp(torch.from_numpy(XM_ei_nn))).numpy(),
        }

    # 2C. Fit Causal Mask_GRU_Sequential
    set_all_seeds(SEED)
    df_tr_meta = j_feat.loc[tr, ["stay_id", "t_hr"]].reset_index(drop=True)
    seqs_fit_x, seqs_fit_y, _ = build_stay_sequences(
        df_tr_meta.loc[is_fit_in].reset_index(drop=True), XM_tr_nn[is_fit_in], y_tr[is_fit_in].astype(np.float32)
    )
    seqs_val_x, _, seqs_val_orig = build_stay_sequences(
        df_tr_meta.loc[is_val_in].reset_index(drop=True), XM_tr_nn[is_val_in]
    )

    gru = CausalMaskGRU(XM_tr_nn.shape[1], hidden_dim=64)
    opt_gru = torch.optim.AdamW(gru.parameters(), lr=1e-3, weight_decay=1e-3)
    crit_raw = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_val, dtype=torch.float32), reduction="none")

    best_gru_auc, best_gru_state, wait_gru = -1.0, None, 0
    stay_batch = 64
    rng_gru = np.random.default_rng(SEED)
    for epoch in range(40):
        gru.train()
        order_stays = rng_gru.permutation(len(seqs_fit_x))
        for b0 in range(0, len(seqs_fit_x), stay_batch):
            b_ids = order_stays[b0:b0 + stay_batch]
            max_l = max(len(seqs_fit_x[idx_s]) for idx_s in b_ids)
            pad_x = np.zeros((len(b_ids), max_l, XM_tr_nn.shape[1]), dtype=np.float32)
            pad_y = np.zeros((len(b_ids), max_l), dtype=np.float32)
            pad_m = np.zeros((len(b_ids), max_l), dtype=np.float32)
            for j, idx_s in enumerate(b_ids):
                L = len(seqs_fit_x[idx_s])
                pad_x[j, :L, :] = seqs_fit_x[idx_s]
                pad_y[j, :L] = seqs_fit_y[idx_s]
                pad_m[j, :L] = 1.0
            opt_gru.zero_grad()
            logits = gru(torch.from_numpy(pad_x))
            loss_mat = crit_raw(logits, torch.from_numpy(pad_y)) * torch.from_numpy(pad_m)
            loss = loss_mat.sum() / max(float(pad_m.sum()), 1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(gru.parameters(), 2.0)
            opt_gru.step()

        val_p_gru = predict_gru_flat(gru, seqs_val_x, seqs_val_orig, int(is_val_in.sum()))
        val_auc = float(roc_auc_score(y_val_np, val_p_gru))
        if val_auc > best_gru_auc + 1e-4:
            best_gru_auc = val_auc
            best_gru_state = {k: v.detach().clone() for k, v in gru.state_dict().items()}
            wait_gru = 0
        else:
            wait_gru += 1
            if wait_gru >= 7:
                break
    gru.load_state_dict(best_gru_state)

    seqs_te_x, _, seqs_te_orig = build_stay_sequences(j_feat.loc[te, ["stay_id", "t_hr"]].reset_index(drop=True), XM_te_nn)
    seqs_m4_x, _, seqs_m4_orig = build_stay_sequences(m_feat[["stay_id", "t_hr"]].reset_index(drop=True), XM_m4_nn)
    seqs_ei_x, _, seqs_ei_orig = build_stay_sequences(e_feat[["stay_id", "t_hr"]].reset_index(drop=True), XM_ei_nn)

    p_gru = {
        "int": predict_gru_flat(gru, seqs_te_x, seqs_te_orig, len(y_te)),
        "M4": predict_gru_flat(gru, seqs_m4_x, seqs_m4_orig, len(y_m4)),
        "eICU": predict_gru_flat(gru, seqs_ei_x, seqs_ei_orig, len(y_ei)),
    }

    # Evaluate new comparators + paired patient-cluster bootstrap vs frozen LightGBM
    preds_lgbm_ge1 = {
        c_nm: pd.read_parquet(OUT / "preds" / f"preds_{c_nm}_ge1.parquet") for c_nm in ("int", "M4", "eICU")
    }
    eval_packs = {
        "int": (y_te, j_pat[te]),
        "M4": (y_m4, m_pat),
        "eICU": (y_ei, e_pat),
    }

    new_tournament = {}
    paired_vs_lgbm = {}
    for m_name, p_map in [
        ("Missingness_Indicator_LR", p_mlr),
        ("Mask_MLP_Neural", p_mlp),
        ("Mask_GRU_Sequential", p_gru),
    ]:
        new_tournament[m_name] = {}
        paired_vs_lgbm[m_name] = {}
        for c_nm, (yv, pat_v) in eval_packs.items():
            pv = p_map[c_nm]
            bt = patient_cluster_boot(yv, pv, pat_v, n_boot=N_BOOT)
            p_lgb = preds_lgbm_ge1[c_nm]["p_raw"].to_numpy(dtype=float)
            pr_diff = paired_patient_boot(yv, pv, p_lgb, pat_v, n_boot=N_BOOT)
            new_tournament[m_name][c_nm] = {
                "auroc": round(float(roc_auc_score(yv, pv)), 4),
                "auroc_ci": bt["auroc_ci"],
                "auprc": round(float(average_precision_score(yv, pv)), 4),
                "auprc_ci": bt["auprc_ci"],
            }
            paired_vs_lgbm[m_name][c_nm] = pr_diff
        print(
            f"  [{m_name:24s}]: int={new_tournament[m_name]['int']['auroc']:.4f} "
            f"| M4={new_tournament[m_name]['M4']['auroc']:.4f} (dLGBM={paired_vs_lgbm[m_name]['M4']['delta_point']:+.4f}) "
            f"| eICU={new_tournament[m_name]['eICU']['auroc']:.4f} (dLGBM={paired_vs_lgbm[m_name]['eICU']['delta_point']:+.4f})",
            flush=True,
        )

    # 3. Severe-AKI (ge3) Baseline-CKD Deconfounding (renal_disease == 0 vs 1)
    print("[3/4] Computing Severe-AKI (ge3) discrimination stratified by pre-existing CKD...", flush=True)
    ckd_maps = {
        "int": j_coh.set_index("hadm_id")["renal_disease"].fillna(0).astype(int).to_dict(),
        "M4": m_coh.set_index("stay_id")["renal_disease"].fillna(0).astype(int).to_dict(),
        "eICU": e_coh.set_index("stay_id")["renal_disease"].fillna(0).astype(int).to_dict(),
    }
    severe_ckd_strata = {}
    for c_nm in ("int", "M4", "eICU"):
        df3 = pd.read_parquet(OUT / "preds" / f"preds_{c_nm}_ge3.parquet")
        df3["ckd"] = df3["stay_id"].map(ckd_maps[c_nm]).fillna(0).astype(int)
        severe_ckd_strata[c_nm] = {}
        for label_s, mask_s in [("No_CKD", df3["ckd"].values == 0), ("Preexisting_CKD", df3["ckd"].values == 1)]:
            sub = df3.loc[mask_s]
            yv = sub["y"].to_numpy(dtype=int)
            pv = sub["p_raw"].to_numpy(dtype=float)
            pat_v = sub["patient_id"].to_numpy()
            n_ev_stays = int(sub.loc[sub["y"] == 1, "stay_id"].nunique())
            if n_ev_stays >= 3 and 0 < yv.sum() < len(yv):
                au = round(float(roc_auc_score(yv, pv)), 4)
                ap = round(float(average_precision_score(yv, pv)), 4)
                prev = float(yv.mean())
                bt = patient_cluster_boot(yv, pv, pat_v, n_boot=N_BOOT)
                severe_ckd_strata[c_nm][label_s] = {
                    "auroc": au,
                    "auroc_ci": bt["auroc_ci"],
                    "auprc": ap,
                    "auprc_ci": bt["auprc_ci"],
                    "prevalence": round(prev, 5),
                    "auprc_fold_over_prev": round(ap / max(prev, 1e-9), 1),
                    "stays": int(sub["stay_id"].nunique()),
                    "event_stays": n_ev_stays,
                    "checkpoints": int(len(yv)),
                    "pos_ckpt": int(yv.sum()),
                }
            else:
                severe_ckd_strata[c_nm][label_s] = {
                    "auroc": None,
                    "stays": int(sub["stay_id"].nunique()),
                    "event_stays": n_ev_stays,
                    "checkpoints": int(len(yv)),
                    "pos_ckpt": int(yv.sum()),
                    "note": "Insufficient event stays (<3) in stratum",
                }
        print(f"  Severe-AKI No-CKD [{c_nm:4s}]: {severe_ckd_strata[c_nm]['No_CKD']}", flush=True)

    # 4. Capacity-stratified & capacity-gated hospital updating summary across all 57 evaluable US hospitals
    print("[4/4] Summarizing capacity-stratified & capacity-gated silent-mode hospital updating...", flush=True)
    hosps = pd.read_csv(OUT / "tables" / "eicu_hospital_heterogeneity_recal.csv")
    assert len(hosps) == 57
    hi = hosps[hosps["event_stays"] >= 20].copy()
    lo = hosps[hosps["event_stays"] < 20].copy()

    # Capacity-gated deployment rule: activate local ridge2p iff local event_stays >= 20, else retain frozen Chinese OOF layer
    hosps["gated_abs_citl"] = np.where(hosps["event_stays"] >= 20, hosps["local_silent_ridge2p_abs_citl"], hosps["transported_abs_citl"])
    hosps["gated_brier"] = np.where(hosps["event_stays"] >= 20, hosps["local_silent_ridge2p_brier"], hosps["transported_brier"])

    hosp_capacity_summary = {
        "capacity_met_ge20_event_stays": {
            "n_hospitals": int(len(hi)),
            "transported_abs_citl_median": round(float(hi["transported_abs_citl"].median()), 4),
            "transported_abs_citl_iqr": np.percentile(hi["transported_abs_citl"], [25, 75]).round(4).tolist(),
            "ridge2p_abs_citl_median": round(float(hi["local_silent_ridge2p_abs_citl"].median()), 4),
            "ridge2p_abs_citl_iqr": np.percentile(hi["local_silent_ridge2p_abs_citl"], [25, 75]).round(4).tolist(),
            "rel_reduction_median_pct": round(100.0 * (1.0 - float(hi["local_silent_ridge2p_abs_citl"].median()) / float(hi["transported_abs_citl"].median())), 1),
            "pct_citl_improved": round(100.0 * float((hi["local_silent_ridge2p_abs_citl"] < hi["transported_abs_citl"]).mean()), 1),
            "pct_brier_improved": round(100.0 * float((hi["local_silent_ridge2p_brier"] < hi["transported_brier"]).mean()), 1),
        },
        "underpowered_lt20_event_stays": {
            "n_hospitals": int(len(lo)),
            "transported_abs_citl_median": round(float(lo["transported_abs_citl"].median()), 4),
            "transported_abs_citl_iqr": np.percentile(lo["transported_abs_citl"], [25, 75]).round(4).tolist(),
            "ridge2p_abs_citl_median": round(float(lo["local_silent_ridge2p_abs_citl"].median()), 4),
            "ridge2p_abs_citl_iqr": np.percentile(lo["local_silent_ridge2p_abs_citl"], [25, 75]).round(4).tolist(),
            "pct_citl_improved": round(100.0 * float((lo["local_silent_ridge2p_abs_citl"] < lo["transported_abs_citl"]).mean()), 1),
            "pct_brier_improved": round(100.0 * float((lo["local_silent_ridge2p_brier"] < lo["transported_brier"]).mean()), 1),
        },
        "capacity_gated_policy_all57": {
            "rule": "Activate Chinese-prior-anchored 2-parameter updating iff local AKI event stays >= 20 (or warmup patients >= 100); otherwise retain frozen Chinese OOF recalibration.",
            "n_hospitals": 57,
            "transported_abs_citl_median": round(float(hosps["transported_abs_citl"].median()), 4),
            "gated_abs_citl_median": round(float(hosps["gated_abs_citl"].median()), 4),
            "rel_reduction_all57_median_pct": round(100.0 * (1.0 - float(hosps["gated_abs_citl"].median()) / float(hosps["transported_abs_citl"].median())), 1),
            "pct_non_degraded_or_improved_citl": round(100.0 * float((hosps["gated_abs_citl"] <= hosps["transported_abs_citl"]).mean()), 1),
            "transported_brier_median": round(float(hosps["transported_brier"].median()), 5),
            "gated_brier_median": round(float(hosps["gated_brier"].median()), 5),
        },
    }
    print(f"  Capacity summary: {json.dumps(hosp_capacity_summary, indent=2)}", flush=True)

    out_payload = {
        "_meta": {
            "date": "2026-12-11",
            "elapsed_sec": round(time.time() - t0, 1),
            "frozen_models_sha256_verified": sha_actual,
            "inner_val_best_auroc": {"Mask_MLP_Neural": round(best_mlp_auc, 4), "Mask_GRU_Sequential": round(best_gru_auc, 4)},
        },
        "new_tournament_ge1": new_tournament,
        "paired_lgbm_minus_comparator": paired_vs_lgbm,
        "severe_aki_ckd_stratified": severe_ckd_strata,
        "hospital_capacity_strata": hosp_capacity_summary,
    }
    out_path = OUT / "rb04c_jbhi_deconfound_results.json"
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== rb04c COMPLETE in {out_payload['_meta']['elapsed_sec']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()

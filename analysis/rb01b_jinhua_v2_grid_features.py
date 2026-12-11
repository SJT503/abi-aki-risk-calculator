# -*- coding: utf-8 -*-
"""rb01b_jinhua_v2_grid_features.py: Strict Pre-Onset Rolling Grid, Full KDIGO Labels & Feature Matrix.

Consumes cached clean series from rb01a_jinhua_v2_extract.py and produces:
  - jinhua_v2_grid_labels.parquet
  - jinhua_v2_features.parquet
  - rb01b_jinhua_grid_report.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("ABI_AKI_PROJECT_ROOT", str(SCRIPT_DIR.parent)))
sys.path.insert(0, str(SCRIPT_DIR))
from gate import gate  # noqa: E402

gate(__file__)

OUT = ROOT / "results" / "route_b_v2"
FFILL_H, W_START, W_END = 96.0, 24.0, 168.0
MANNITOL_MW = 182.17
t0_all = time.time()

coh = pd.read_parquet(OUT / "jinhua_v2_cohort.parquet")
labs = pd.read_parquet(OUT / "jinhua_v2_labs.parquet")
vits = pd.read_parquet(OUT / "jinhua_v2_vitals.parquet")
meds_df = pd.read_parquet(OUT / "jinhua_v2_meds.parquet")
vent_df = pd.read_parquet(OUT / "jinhua_v2_vent.parquet")
rrt_df = pd.read_parquet(OUT / "jinhua_v2_rrt.parquet")
osmo_bol_df = pd.read_parquet(OUT / "jinhua_v2_osmo_boluses.parquet")

los_map = coh.set_index("hadm_id").los_icu_h.to_dict()
rrt_first_map = rrt_df.groupby("hadm_id").hr.min().to_dict()

print("=== [1/3] Building 24h Landmark Event Axis & Pre-Onset 6h Grid ===", flush=True)
cr_all = labs[labs.fam == "cr"].copy()
cr_wide = cr_all[(cr_all.hr > -24.0) & (cr_all.hr <= 245.0) & cr_all.val.between(0.1, 30.0)].sort_values(["hadm_id", "hr"], kind="mergesort").copy()


def scan_kdigo_axis(g, base, rrt_h):
    hr = g.hr.to_numpy(float)
    val = g.val.to_numpy(float)
    n = len(hr)
    is_k1 = np.zeros(n, dtype=bool)
    for i in range(n):
        hi, vi = hr[i], val[i]
        m_tr = (hr >= hi - 48.0 - 1e-9) & (hr <= hi)
        rise48 = vi - float(val[m_tr].min())
        if (vi / max(base, 0.1) >= 1.5 - 1e-9) or (rise48 >= 0.3 - 1e-9):
            is_k1[i] = True
    if np.any(is_k1 & (hr >= 0.0) & (hr <= W_START)):
        return "prevalent_24h", np.nan, np.nan
    if np.any(is_k1 & (hr < 0.0)):
        return "carryin_prevalent", np.nan, np.nan
    if pd.notna(rrt_h) and rrt_h <= W_START:
        return "rrt_before_24h", np.nan, np.nan
    viw = (hr + FFILL_H > W_START) & (hr < W_END)
    if not viw.any():
        return "no_evaluable_evidence", np.nan, np.nan
    post_idx = np.where(is_k1 & (hr > W_START))[0]
    cr_on = float(hr[post_idx[0]]) if len(post_idx) else np.nan
    rrt_in = float(rrt_h) if (pd.notna(rrt_h) and W_START < rrt_h <= 245.0) else np.nan
    cands = [x for x in (cr_on, rrt_in) if pd.notna(x)]
    first_any = float(min(cands)) if cands else np.nan
    return "at_risk_ok", first_any, rrt_in


cr_gmap = dict(tuple(cr_wide.groupby("hadm_id", sort=False)))
axis_rows = []
for hadm in coh.hadm_id:
    rrt_h = float(rrt_first_map.get(hadm, np.nan))
    g = cr_gmap.get(hadm)
    if g is None:
        axis_rows.append((hadm, np.nan, "no_cr", np.nan, rrt_h))
        continue
    pre = g[g.hr < 0.0]
    w24 = g[(g.hr >= 0.0) & (g.hr <= 24.0)]
    base = float(w24.val.min()) if len(w24) else (float(pre.val.min()) if len(pre) else np.nan)
    if pd.isna(base) or base < 0.1:
        axis_rows.append((hadm, np.nan, "no_base", np.nan, rrt_h))
        continue
    st_code, first_any_onset, rrt_in_win = scan_kdigo_axis(g, base, rrt_h)
    axis_rows.append((hadm, base, st_code, first_any_onset, rrt_in_win))

AX_DF = pd.DataFrame(axis_rows, columns=["hadm_id", "cr_base", "axis_status", "onset_hr", "rrt_onset_hr"])
print("  Axis funnel:", AX_DF.axis_status.value_counts().to_dict(), flush=True)
kept_ax = AX_DF[AX_DF.axis_status == "at_risk_ok"].copy()
cr_wide_map = {h: (gg.hr.to_numpy(float), gg.val.to_numpy(float)) for h, gg in cr_wide.groupby("hadm_id", sort=False)}


def kdigo_stage_in_window(cr_hrs, cr_vals, base, rrt_h, t_lo_excl, t_hi_incl):
    has_rrt = pd.notna(rrt_h) and (t_lo_excl < rrt_h <= t_hi_incl)
    st_cr = 0
    if cr_hrs is not None:
        m = (cr_hrs > t_lo_excl) & (cr_hrs <= t_hi_incl)
        if m.any():
            b_safe = max(base, 0.1)
            for idx_i in np.where(m)[0]:
                hi_t, vi = cr_hrs[idx_i], cr_vals[idx_i]
                fold_i = vi / b_safe
                m_tr = (cr_hrs >= hi_t - 48.0 - 1e-9) & (cr_hrs <= hi_t)
                ac03_i = (vi - float(cr_vals[m_tr].min())) >= 0.3 - 1e-9
                aki1_i = (fold_i >= 1.5 - 1e-9) or ac03_i
                st_i = 1 if aki1_i else 0
                if fold_i >= 2.0 - 1e-9:
                    st_i = 2
                if (fold_i >= 3.0 - 1e-9) or (vi >= 4.0 - 1e-9 and aki1_i):
                    st_i = 3
                if st_i > st_cr:
                    st_cr = st_i
    return (3 if has_rrt else st_cr), st_cr


grid_rows = []
for r in kept_ax.itertuples():
    onset = r.onset_hr if pd.notna(r.onset_hr) else np.inf
    rrt_h = r.rrt_onset_hr
    tmax = min(los_map[r.hadm_id] - 6.0, 168.0)
    ch_arr, cv_arr = cr_wide_map.get(r.hadm_id, (None, None))
    for t in np.arange(24.0, tmax + 1e-9, 6.0):
        if t >= onset:
            break
        st48, st48_cr = kdigo_stage_in_window(ch_arr, cv_arr, r.cr_base, rrt_h, t, t + 48.0)
        st24, _ = kdigo_stage_in_window(ch_arr, cv_arr, r.cr_base, rrt_h, t, t + 24.0)
        st54, _ = kdigo_stage_in_window(ch_arr, cv_arr, r.cr_base, rrt_h, t, t + 54.0)
        st72, _ = kdigo_stage_in_window(ch_arr, cv_arr, r.cr_base, rrt_h, t, t + 72.0)
        grid_rows.append((
            r.hadm_id, float(t), float(r.cr_base),
            float(r.onset_hr) if pd.notna(r.onset_hr) else np.nan,
            float(rrt_h) if pd.notna(rrt_h) else np.nan,
            int(st48 >= 1), int(st48 >= 2), int(st48 >= 3), int(st48_cr >= 3),
            int(st24 >= 1), int(st24 >= 3),
            int(st54 >= 1), int(st54 >= 3),
            int(st72 >= 1), int(st72 >= 3),
        ))

grid_df = pd.DataFrame(grid_rows, columns=[
    "stay_id", "t_hr", "cr_base", "onset_hr", "rrt_onset_hr",
    "ge1", "ge2", "ge3", "ge3_cronly",
    "ge1_24h", "ge3_24h", "ge1_54h", "ge3_54h", "ge1_72h", "ge3_72h",
])

print("=== [2/3] Computing Rolling Features (Zero Future Leakage <= t, Native NaN) ===", flush=True)


def wf(hrs, vals, t, w=24.0):
    i_hi = np.searchsorted(hrs, t, side="right")
    i_lo = np.searchsorted(hrs, t - w, side="right")
    if i_hi <= i_lo:
        return None, i_hi - 1
    hh = hrs[i_lo:i_hi]
    vv = vals[i_lo:i_hi]
    n = len(vv)
    slope = float(np.polyfit(hh, vv, 1)[0]) if n >= 2 and (hh[-1] - hh[0]) > 0 else 0.0
    sd = float(np.std(vv, ddof=1)) if n >= 2 else np.nan
    mu = float(np.mean(vv))
    cv = float(sd / abs(mu)) if n >= 2 and abs(mu) > 1e-9 else np.nan
    return {
        "last": float(vv[-1]), "min": float(vv.min()), "max": float(vv.max()),
        "delta": float(vv[-1] - vv[0]), "slope": slope, "n": int(n),
        "h_last": float(t - hh[-1]), "sd": sd, "cv": cv,
    }, i_hi - 1


grid_sids = set(grid_df.stay_id)
ser_by_sid = {}
for df_src in (labs[labs.hadm_id.isin(grid_sids)], vits[vits.hadm_id.isin(grid_sids)]):
    for (hadm, fam), gg in df_src.groupby(["hadm_id", "fam"]):
        gg = gg.sort_values("hr", kind="mergesort")
        ser_by_sid.setdefault(hadm, {})[fam] = (gg.hr.to_numpy(float), gg.val.to_numpy(float))

med_by_sid = {}
for (hadm, fam), gg in meds_df[meds_df.hadm_id.isin(grid_sids)].groupby(["hadm_id", "fam"]):
    med_by_sid.setdefault(hadm, {})[fam] = (gg.st_hr.to_numpy(float), gg.et_hr.to_numpy(float))

vent_by_sid = {h: (gg.st_hr.to_numpy(float), gg.et_hr.to_numpy(float))
               for h, gg in vent_df[vent_df.hadm_id.isin(grid_sids)].groupby("hadm_id")}

osmo_by_sid = {}
if len(osmo_bol_df):
    for hadm, gg in osmo_bol_df[osmo_bol_df.hadm_id.isin(grid_sids)].groupby("hadm_id"):
        gg = gg.sort_values("hr", kind="mergesort")
        osmo_by_sid[hadm] = (gg.hr.to_numpy(float), gg.mannitol_g.to_numpy(float), gg.hts_meq.to_numpy(float))

coh_idx = coh.set_index("hadm_id")
MED_FAMS = ("norepi", "epi", "dopa", "dobo", "vaso", "propofol", "dex", "mido", "furosemide", "mannitol", "hts")
W48_FAMS = ("cr", "bun", "hr_rate", "sbp", "mbp")

feat_rows = []
t0_loop = time.time()
grouped_grid = list(grid_df.groupby("stay_id", sort=False))
for pi, (sid, g) in enumerate(grouped_grid):
    if pi % 1000 == 0:
        print(f"    stay {pi}/{len(grouped_grid)} ({time.time() - t0_loop:.1f}s)", flush=True)
    c_row = coh_idx.loc[sid]
    age_v, male_v, charl_v = float(c_row.age), int(c_row.male), float(c_row.charlson)
    s_dict = ser_by_sid.get(sid, {})
    m_dict = med_by_sid.get(sid, {})
    v_pair = vent_by_sid.get(sid, None)
    o_tup = osmo_by_sid.get(sid, None)

    for row_g in g.itertuples():
        t = float(row_g.t_hr)
        base = float(row_g.cr_base)
        r = {"stay_id": sid, "t_hr": t, "age": age_v, "male": male_v, "charlson": charl_v, "cr_base": base}
        for nm, (hrs_s, vals_s) in s_dict.items():
            f, j_locf = wf(hrs_s, vals_s, t, 24.0)
            if f is not None:
                for k, v in f.items():
                    r[f"{nm}_{k}"] = v
            if j_locf >= 0:
                r[f"{nm}_locf"] = float(vals_s[j_locf])
                r[f"{nm}_locf_age"] = float(t - hrs_s[j_locf])

        if "cr_last" in r and pd.notna(base):
            r["cr_ratio_base"] = r["cr_last"] / base
            r["cr_delta_since_adm"] = r["cr_last"] - base
        if "cr_locf" in r and pd.notna(base):
            r["cr_locf_ratio_base"] = r["cr_locf"] / base
            r["cr_locf_delta_base"] = r["cr_locf"] - base
        if "bun_locf" in r and "cr_locf" in r:
            r["bun_cr_ratio"] = r["bun_locf"] / max(r["cr_locf"], 0.1)

        for nm in W48_FAMS:
            if nm in s_dict:
                h, v = s_dict[nm]
                i_hi = np.searchsorted(h, t, side="right")
                i_lo = np.searchsorted(h, t - 48.0, side="right")
                if i_hi > i_lo:
                    hh, vv = h[i_lo:i_hi], v[i_lo:i_hi]
                    r[f"{nm}_last48"] = float(vv[-1])
                    r[f"{nm}_delta48"] = float(vv[-1] - vv[0])
                    r[f"{nm}_slope48"] = float(np.polyfit(hh, vv, 1)[0]) if len(vv) >= 2 and (hh[-1] - hh[0]) > 0 else 0.0
                    r[f"{nm}_sd48"] = float(np.std(vv, ddof=1)) if len(vv) >= 2 else np.nan

        for mnm in MED_FAMS:
            if mnm in m_dict:
                sa, ea = m_dict[mnm]
                r[f"{mnm}_on"] = int(np.any((sa <= t) & (ea >= t)))
                r[f"{mnm}_on_24h"] = int(np.any((sa <= t) & (ea > t - 24.0)))
                r[f"{mnm}_n24"] = int(np.sum((sa > t - 24.0) & (sa <= t)))
            else:
                r[f"{mnm}_on"] = 0
                r[f"{mnm}_on_24h"] = 0
                r[f"{mnm}_n24"] = 0
        r["osmo_on_24h"] = int(r["mannitol_on_24h"] == 1 or r["hts_on_24h"] == 1)
        r["vent_on_24h"] = int(np.any((v_pair[0] <= t) & (v_pair[1] > t - 24.0))) if v_pair is not None else 0

        if o_tup is not None:
            oh, omg, ohm = o_tup
            m_cum = (oh >= 0.0) & (oh <= t)
            m_24 = (oh > t - 24.0) & (oh <= t)
            mg_24 = float(omg[m_24].sum()) if m_24.any() else 0.0
            hm_24 = float(ohm[m_24].sum()) if m_24.any() else 0.0
            r["osmo_quant_mannitol_g_24h"] = mg_24
            r["osmo_quant_mannitol_g_cum"] = float(omg[m_cum].sum()) if m_cum.any() else 0.0
            r["osmo_quant_hts_meq_24h"] = hm_24
            r["osmo_quant_hts_meq_cum"] = float(ohm[m_cum].sum()) if m_cum.any() else 0.0
            r["osmo_quant_total_mosm_24h"] = mg_24 * 1000.0 / MANNITOL_MW + 2.0 * hm_24
        else:
            r["osmo_quant_mannitol_g_24h"] = 0.0
            r["osmo_quant_mannitol_g_cum"] = 0.0
            r["osmo_quant_hts_meq_24h"] = 0.0
            r["osmo_quant_hts_meq_cum"] = 0.0
            r["osmo_quant_total_mosm_24h"] = 0.0

        feat_rows.append(r)

F = pd.DataFrame(feat_rows)

print("=== [3/3] Verifying Dual-Branch Zero Circularity, Subject Split & Saving ===", flush=True)
n_def_ratio = int((F.get("cr_locf_ratio_base", pd.Series(0.0, index=F.index)).fillna(0.0) >= 1.5 - 1e-9).sum())
n_def_ac03 = 0
for row_g in grid_df.itertuples():
    ch_a, cv_a = cr_wide_map.get(row_g.stay_id, (None, None))
    if ch_a is not None:
        m_le = ch_a <= row_g.t_hr + 1e-12
        for idx_i in np.where(m_le)[0]:
            hi_t = ch_a[idx_i]
            m_tr = (ch_a >= hi_t - 48.0 - 1e-9) & (ch_a <= hi_t)
            if cv_a[idx_i] - float(cv_a[m_tr].min()) >= 0.3 - 1e-9:
                n_def_ac03 += 1
                break
n_def_pos = n_def_ratio + n_def_ac03
assert n_def_pos == 0, f"Definitional circularity check failed: ratio_ge15={n_def_ratio}, acute03={n_def_ac03}!"
assert not any(c.startswith("cr_full") for c in F.columns), "Duplicate cr_full_* columns found!"

grid_df.to_parquet(OUT / "jinhua_v2_grid_labels.parquet", index=False)
F.to_parquet(OUT / "jinhua_v2_features.parquet", index=False)

sub_map = coh.set_index("hadm_id").subject_id.to_dict()
grid_df["subject_id"] = grid_df.stay_id.map(sub_map)
subjects = np.array(sorted(grid_df.subject_id.unique()))
np.random.seed(42)
perm = np.random.permutation(len(subjects))
tr_sub = set(subjects[perm[:int(0.8 * len(subjects))]])
assert len(tr_sub & (set(subjects) - tr_sub)) == 0
tr_m = grid_df.subject_id.isin(tr_sub)

rep = {
    "date": "2026-12-11",
    "elapsed_sec": round(time.time() - t0_all, 1),
    "axis_status": AX_DF.axis_status.value_counts().to_dict(),
    "definitional_positives_at_checkpoint_t": n_def_pos,
    "grid_stays": int(grid_df.stay_id.nunique()),
    "grid_unique_patients": int(grid_df.subject_id.nunique()),
    "grid_checkpoints": int(len(grid_df)),
    "feature_columns_total": int(F.shape[1]),
    "split_48h_full_kdigo": {
        "train_80": {
            "stays": int(grid_df[tr_m].stay_id.nunique()),
            "subjects": int(grid_df[tr_m].subject_id.nunique()),
            "checkpoints": int(tr_m.sum()),
            "ge1_stays": int(grid_df[tr_m & (grid_df.ge1 == 1)].stay_id.nunique()),
            "ge1_ckpt": int(grid_df.loc[tr_m, "ge1"].sum()),
            "ge2_stays": int(grid_df[tr_m & (grid_df.ge2 == 1)].stay_id.nunique()),
            "ge2_ckpt": int(grid_df.loc[tr_m, "ge2"].sum()),
            "ge3_stays": int(grid_df[tr_m & (grid_df.ge3 == 1)].stay_id.nunique()),
            "ge3_ckpt": int(grid_df.loc[tr_m, "ge3"].sum()),
            "ge3_cronly_stays": int(grid_df[tr_m & (grid_df.ge3_cronly == 1)].stay_id.nunique()),
        },
        "test_20": {
            "stays": int(grid_df[~tr_m].stay_id.nunique()),
            "subjects": int(grid_df[~tr_m].subject_id.nunique()),
            "checkpoints": int((~tr_m).sum()),
            "ge1_stays": int(grid_df[(~tr_m) & (grid_df.ge1 == 1)].stay_id.nunique()),
            "ge1_ckpt": int(grid_df.loc[~tr_m, "ge1"].sum()),
            "ge2_stays": int(grid_df[(~tr_m) & (grid_df.ge2 == 1)].stay_id.nunique()),
            "ge2_ckpt": int(grid_df.loc[~tr_m, "ge2"].sum()),
            "ge3_stays": int(grid_df[(~tr_m) & (grid_df.ge3 == 1)].stay_id.nunique()),
            "ge3_ckpt": int(grid_df.loc[~tr_m, "ge3"].sum()),
            "ge3_cronly_stays": int(grid_df[(~tr_m) & (grid_df.ge3_cronly == 1)].stay_id.nunique()),
        },
    },
    "rectified_exposure_rates": {
        "vent_on_24h_ckpt_rate": round(float(F.vent_on_24h.mean()), 4),
        "osmo_on_24h_ckpt_rate": round(float(F.osmo_on_24h.mean()), 4),
        "mannitol_exposed_stays": int((F.groupby("stay_id").osmo_quant_mannitol_g_cum.max() > 0).sum()),
        "hts_exposed_stays": int((F.groupby("stay_id").osmo_quant_hts_meq_cum.max() > 0).sum()),
        "hosp_mortality_grid_stays": int(coh.set_index("hadm_id").loc[grid_df.stay_id.unique(), "hosp_mortality"].sum()),
        "neuro_consciousness_grid": coh.set_index("hadm_id").loc[grid_df.stay_id.unique(), "neuro_consciousness"].value_counts().to_dict(),
    },
}
with open(OUT / "rb01b_jinhua_grid_report.json", "w", encoding="utf-8") as fh:
    json.dump(rep, fh, ensure_ascii=False, indent=2)
print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)

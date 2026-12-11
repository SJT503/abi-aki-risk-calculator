# -*- coding: utf-8 -*-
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

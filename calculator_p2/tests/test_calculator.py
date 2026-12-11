# -*- coding: utf-8 -*-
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

FROZEN_SHA = {
    "calibration.json": "1d9b6eb46656a304176750c349edf211ffb6d2cde8db635d20e733e77b50a6a0",
    "features.json": "6a6eca139cb0e2431cb8aef30806045f0c0a28a8030f0f77b3b2493d986dec10",
    "features_spec.json": "b8a71124b339fa03a17fa68d0617413c1a0b62f5dbeda2622cfa5692aa190c0a",
    "model_anyaki.joblib": "30e6fde53e3237940e9b9b1aee89c8d9b4934860fb0934915c66512e5b34f247",
    "model_severeaki.joblib": "c343fd5ca1e1e044ca08485daa0c9b3c8676d7e66b653f7361b958f12d7d24aa"
}
MUST_TOKENS = ["9,879", "9,932", "236", "0.804", "0.844 \u00b7 0.812", "The authors received no specific funding for this work."]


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
    peaks_any, peaks_sev = {}, {}
    for n in ("low_rise", "intermediate", "rapid_rise"):
        d = pd.read_csv(ROOT / "examples_local" / f"demo_{n}.csv")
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
    widget = re.compile(r"st\.(slider|number_input|checkbox|selectbox|text_input|radio|toggle|select_slider)\(([^\n]*)")
    for m in widget.finditer(src):
        assert not re.search(r"urine|\buo\b|gcs|glasgow|尿量", m.group(0), re.I)
    for token in MUST_TOKENS:
        assert token in src, token


def test_app_runs_headless_en_zh():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.radio(key="lang").options) == 2
    at.radio(key="lang").set_value("中文").run()
    assert not at.exception

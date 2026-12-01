import os
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="NABDA-AI — 7 Functions", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODELS_ROOT = BASE_DIR / "models"
if not MODELS_ROOT.exists() and Path(r"E:\NABDA-AI\models").exists():
    MODELS_ROOT = Path(r"E:\NABDA-AI\models")


@st.cache_data(show_spinner=False)
def _index_repo_files(root_dir: str):
    """Index filenames -> list of paths across the repo root and subdirectories."""
    index = {}
    root = Path(root_dir)
    for p in root.rglob("*"):
        if p.is_file():
            index.setdefault(p.name, []).append(p)
    return index


def resolve_artifact_path(relative_parts, filename: str):
    """Resolve nested path first, then fallback to root or any matching file in repo."""
    nested = MODELS_ROOT.joinpath(*relative_parts, filename)
    if nested.exists():
        return nested

    root_file = BASE_DIR / filename
    if root_file.exists():
        return root_file

    repo_index = _index_repo_files(str(BASE_DIR))
    matches = repo_index.get(filename, [])
    if matches:
        return matches[0]
    return None


SUMMARY_PATH = resolve_artifact_path([], "00_training_results_summary.csv")

BATTERY_TYPES = [
    "OPzS",
    "OPzV",
    "Flooded_Lead_Acid",
    "AGM",
    "GEL",
    "Lead_Carbon",
    "EFB",
]

FUNCTIONS = [
    "01_Battery_Diagnosis",
    "02_SOH_Estimation",
    "03_Sulfation_Detection",
    "04_Recovery_Decision",
    "05_Treatment_Optimization",
    "06_Performance_Evaluation",
    "07_Continuous_Learning",
]

BOUNDS = {
    "OPzS": (1.80, 2.40),
    "OPzV": (1.80, 2.38),
    "Flooded_Lead_Acid": (10.50, 14.40),
    "AGM": (10.80, 14.60),
    "GEL": (10.80, 14.20),
    "Lead_Carbon": (10.80, 14.50),
    "EFB": (10.50, 14.40),
}

PRESETS = {
    "Healthy / Normal": {"v_cell": 2.14, "v_pack": 12.75, "i": -8.0, "t": 26.0, "soc": 85.0, "soh": 95.0, "cyc": 20},
    "Sulfated / Degraded": {"v_cell": 1.96, "v_pack": 11.85, "i": -18.0, "t": 34.0, "soc": 42.0, "soh": 83.5, "cyc": 75},
    "Near End-of-Life": {"v_cell": 1.88, "v_pack": 11.20, "i": -25.0, "t": 38.0, "soc": 22.0, "soh": 80.2, "cyc": 105},
}


def validate_inputs(btype, reading):
    issues = []
    v = float(reading["Voltage_V"])
    i = float(reading["Current_A"])
    t = float(reading["Temperature_C"])
    soc = float(reading["SOC_Percent"])
    cyc = float(reading["Cycle_Number"])

    v_min, v_max = BOUNDS.get(btype, (1.80, 14.60))
    if not (v_min * 0.85 <= v <= v_max * 1.15):
        issues.append(f"Voltage_V ({v}) outside [{v_min}..{v_max}]")
    if abs(i) > 500.0:
        issues.append(f"Current_A ({i}) outside [-500..500]A")
    if not (-20.0 <= t <= 70.0):
        issues.append(f"Temperature_C ({t}) outside [-20..70]C")
    if not (0.0 <= soc <= 105.0):
        issues.append(f"SOC_Percent ({soc}) outside [0..105]%")
    if cyc < 1.0:
        issues.append("Cycle_Number must be >= 1")
    return len(issues) == 0, issues


def build_features(reading, feature_cols):
    row = dict(reading)
    v = float(row.get("Voltage_V", 0.0))
    i = float(row.get("Current_A", 0.0))
    soc = float(row.get("SOC_Percent", 50.0))
    soh = float(row.get("SOH_Percent", 90.0))

    row.setdefault("Calc_Power_W", v * i)
    row.setdefault("Abs_Current_A", abs(i))
    row.setdefault("Eff_Resistance_Ohm", v / (abs(i) + 1e-3))
    row.setdefault("SOC_SOH_Ratio", soc / (soh + 1e-3))

    vec = []
    for col in feature_cols:
        try:
            val = float(row.get(col, 0.0))
        except Exception:
            val = 0.0
        if not np.isfinite(val):
            val = 0.0
        vec.append(val)
    return np.asarray([vec], dtype=float)


def clamp_val(target_col, val):
    v = float(val)
    if not np.isfinite(v):
        return 0.0
    if target_col in ("SOH_Percent", "Sulfation_Index_Pct"):
        return round(max(0.0, min(100.0, v)), 4)
    if target_col == "Power_W":
        return round(max(0.0, v), 4)
    return round(v, 4)


@st.cache_resource(show_spinner=False)
def load_model_bundle(path_str: str):
    return joblib.load(path_str)


def run_inference(btype, reading):
    rows = []
    for fn_dir in FUNCTIONS:
        filename = f"{btype}_{fn_dir}_model.joblib"
        mpath = resolve_artifact_path([btype, fn_dir], filename)
        if mpath is None or not os.path.exists(mpath):
            rows.append({
                "Function": fn_dir,
                "Target": "-",
                "Prediction": "Missing",
                "Model": "-",
                "Holdout_W2_%": "-",
            })
            continue

        bundle = load_model_bundle(str(mpath))
        X = build_features(reading, bundle.get("feature_cols", []))
        if bundle.get("scaler") is not None:
            X = bundle["scaler"].transform(X)

        raw_pred = bundle["model"].predict(X)[0]
        target_col = str(bundle.get("target_col", ""))
        if bundle.get("is_classification") and bundle.get("label_encoder") is not None:
            pred = str(bundle["label_encoder"].inverse_transform([int(round(float(raw_pred)))])[0])
        else:
            pred = clamp_val(target_col, raw_pred)

        rows.append({
            "Function": fn_dir,
            "Target": target_col,
            "Prediction": pred,
            "Model": bundle.get("model_name", ""),
            "Holdout_W2_%": bundle.get("holdout_within_2pct", ""),
        })
    return pd.DataFrame(rows)


st.title("NABDA-AI — 7 Intelligent Battery Functions")
st.caption("Lead-Acid Battery Diagnostics, Health, Sulfation, Recovery, Optimization, Performance & Learning")

col_left, col_right = st.columns([1, 2])

with col_left:
    btype = st.selectbox("Battery Type", BATTERY_TYPES, index=0)
    preset_name = st.selectbox("Quick Scenario", list(PRESETS.keys()), index=0)
    p = PRESETS[preset_name]
    default_v = p["v_cell"] if btype in ("OPzS", "OPzV") else p["v_pack"]

    v_in = st.number_input("Voltage_V", value=float(default_v), step=0.05)
    i_in = st.number_input("Current_A", value=float(p["i"]), step=0.5)
    t_in = st.number_input("Temperature_C", value=float(p["t"]), step=0.5)
    soc_in = st.number_input("SOC_Percent", value=float(p["soc"]), step=1.0)
    soh_in = st.number_input("SOH_Percent (Ref)", value=float(p["soh"]), step=0.5)
    cyc_in = st.number_input("Cycle_Number", value=int(p["cyc"]), min_value=1, step=1)
    run_btn = st.button("Run 7 Functions", type="primary", use_container_width=True)

with col_right:
    reading = {
        "Voltage_V": v_in,
        "Current_A": i_in,
        "Temperature_C": t_in,
        "SOC_Percent": soc_in,
        "SOH_Percent": soh_in,
        "Cycle_Number": cyc_in,
    }
    ok, issues = validate_inputs(btype, reading)
    if ok:
        st.success(f"Physical Validation Passed for {btype}")
    else:
        st.warning("Physical Check Warnings: " + " | ".join(issues))

    if run_btn or True:
        pred_df = run_inference(btype, reading)
        st.subheader(f"Predictions — {btype}")
        st.dataframe(pred_df, use_container_width=True, hide_index=True)

    if SUMMARY_PATH is not None and SUMMARY_PATH.exists():
        st.subheader("Training Summary (49 Models)")
        sum_df = pd.read_csv(SUMMARY_PATH, encoding="utf-8-sig")
        st.dataframe(sum_df, use_container_width=True, hide_index=True)

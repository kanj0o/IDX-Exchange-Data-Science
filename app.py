"""
app.py  --  Week 9: simple California home price prediction app (Streamlit).

User enters LivingArea, bedrooms, bathrooms and lot size -> app shows the
estimated close price.

Run:
    streamlit run app.py

Requires models/avm_app_model.joblib, created by:
    python train_app_model.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "avm_app_model.joblib"
SQFT_PER_ACRE = 43_560

# Input limits mirror the cleaning rules in 02_preprocessing.ipynb
LIMITS = {
    "LivingArea": (150, 16_000),             # sq ft
    "BedroomsTotal": (1, 12),
    "BathroomsTotalInteger": (1, 15),
    "LotSizeSquareFeet": (500, 4_356_000),   # up to 100 acres
}

st.set_page_config(page_title="CA Home Price Estimator", page_icon="🏠", layout="centered")


# --------------------------------------------------------------------------- #
# Load model + preprocessing artifacts once per server process
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model...")
def load_artifact(path: Path):
    if not path.exists():
        return None
    artifact = joblib.load(path)

    # Guard against silently mismatched preprocessing: the feature list saved at
    # training time must equal what the fitted model actually expects.
    expected = list(artifact["model"].booster_.feature_name())
    assert list(artifact["features"]) == expected, (
        f"Saved feature list {artifact['features']} does not match the model's "
        f"expected input {expected}. Re-run train_app_model.py."
    )
    return artifact


def predict_price(artifact, row: dict) -> float:
    """Build the model input exactly as in training and return a price in dollars."""
    X = pd.DataFrame([row])[artifact["features"]]          # same columns, same order
    pred = artifact["model"].predict(X)[0]
    if artifact.get("log_target"):
        pred = np.expm1(pred)                              # model was trained on log1p(price)
    return float(pred)


artifact = load_artifact(MODEL_PATH)

# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
st.title("🏠 California Home Price Estimator")
st.caption("Single-family residences · model trained on CRMLS sold listings")

if artifact is None:
    st.error(
        f"Model file not found at `{MODEL_PATH}`.\n\n"
        "Run `python train_app_model.py` from the repo root first, then reload this page."
    )
    st.stop()

st.subheader("Property details")
col1, col2 = st.columns(2)
with col1:
    living_area = st.number_input("Living area (sq ft)", min_value=LIMITS["LivingArea"][0],
                                  max_value=LIMITS["LivingArea"][1], value=1_800, step=50)
    beds = st.number_input("Bedrooms", min_value=LIMITS["BedroomsTotal"][0],
                           max_value=LIMITS["BedroomsTotal"][1], value=3, step=1)
    baths = st.number_input("Bathrooms", min_value=LIMITS["BathroomsTotalInteger"][0],
                            max_value=LIMITS["BathroomsTotalInteger"][1], value=2, step=1)
with col2:
    lot_known = st.checkbox("I know the lot size", value=True)
    lot_unit = st.radio("Lot size unit", ["Square feet", "Acres"], horizontal=True,
                        disabled=not lot_known)
    if lot_unit == "Acres":
        lot_input = st.number_input("Lot size (acres)", 0.01, 100.0, value=0.15,
                                    step=0.05, format="%.2f", disabled=not lot_known)
        lot_sqft = lot_input * SQFT_PER_ACRE
    else:
        lot_input = st.number_input("Lot size (sq ft)", LIMITS["LotSizeSquareFeet"][0],
                                    LIMITS["LotSizeSquareFeet"][1], value=6_500, step=100,
                                    disabled=not lot_known)
        lot_sqft = float(lot_input)

lot_value = float(np.clip(lot_sqft, *LIMITS["LotSizeSquareFeet"])) if lot_known else np.nan

# Warn (don't block) when an input is outside what the model mostly saw in training
warnings_out = []
row = {
    "LivingArea": float(living_area),
    "BedroomsTotal": float(beds),
    "BathroomsTotalInteger": float(baths),
    "LotSizeSquareFeet": lot_value,
}
for feat, (lo, hi) in artifact["feature_ranges"].items():
    v = row[feat]
    if not np.isnan(v) and not (lo <= v <= hi):
        warnings_out.append(f"{feat} = {v:,.0f} is outside the typical training range "
                            f"({lo:,.0f}–{hi:,.0f}); treat the estimate with extra caution.")
if baths > beds + 4:
    warnings_out.append("Bathroom count looks high relative to bedrooms. Please double-check.")
if living_area / max(beds, 1) < 150:
    warnings_out.append("Very little living area per bedroom. Please double-check the inputs.")

if st.button("Estimate price", type="primary", use_container_width=True):
    try:
        price = predict_price(artifact, row)
    except Exception as exc:                                # surface, don't crash
        st.error(f"Prediction failed: {exc}")
        st.stop()

    lo_b, hi_b = artifact["price_bounds"]
    price = max(price, 0.0)

    st.divider()
    st.metric("Estimated close price", f"${price:,.0f}")

    mdape = artifact["metrics"]["test"]["MdAPE_%"] / 100
    st.write(
        f"Typical range: **${price * (1 - mdape):,.0f} – ${price * (1 + mdape):,.0f}** "
        f"(±{mdape:.0%}, the model's median error on its test month)."
    )
    if not lot_known:
        st.info("Lot size was left blank, so the model estimated without it.")
    if not (lo_b <= price <= hi_b):
        st.warning(f"This estimate is outside ${lo_b:,.0f}–${hi_b:,.0f}, the price range the "
                   "model was trained on. Treat it with extra caution.")
    for w in warnings_out:
        st.warning(w)

with st.expander("About this model"):
    m, meta = artifact["metrics"], artifact["meta"]
    st.markdown(
        f"""
- **Model:** LightGBM, inputs: living area, bedrooms, bathrooms, lot size
- **Training window:** {meta['train_window']} ({meta['n_train']:,} sales)
- **Test month:** {meta['test_month']} ({meta['n_test']:,} sales, never used for tuning)
- **Test accuracy:** MdAPE {m['test']['MdAPE_%']:.1f}% · MAPE {m['test']['MAPE_%']:.1f}% · R² {m['test']['R2']:.2f}
- **Linear Regression baseline (same data):** MdAPE {m['baseline_test']['MdAPE_%']:.1f}% · R² {m['baseline_test']['R2']:.2f}

**Limitations.** This simplified app uses only four property characteristics and **no
location**, so it cannot tell a $900K home in one city from a $400K home in another with the
same size. The full project model (notebooks 05–06) also uses ZIP/county price history, school
district, coordinates and more, and is considerably more accurate. This is an estimate, not an appraisal.
"""
    )

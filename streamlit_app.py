from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "irrigation_model.joblib"
META_PATH = ROOT / "artifacts" / "model_metadata.json"

st.set_page_config(
    page_title="Smart Crop Irrigation",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Smart Crop Irrigation Prediction")
st.write(
    "Enter crop and environmental conditions to estimate whether irrigation "
    "is predicted to be required."
)

# Load the saved preprocessing + model pipeline.
if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.info("Make sure this app is inside the project folder and the artifacts folder is present.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.warning(
        "If you see a scikit-learn version warning, install the version used "
        "when the model was trained. Check requirements.txt/model metadata."
    )
    st.stop()

metadata = {}
if META_PATH.exists():
    try:
        metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception:
        metadata = {}

# Class 2's meaning should be confirmed against the dataset documentation.
# Keep this label clearly marked as provisional until confirmed.
labels = {
    0: "No Irrigation",
    1: "Irrigation Required",
    2: "Other Condition (confirm dataset meaning)"
}

with st.form("prediction_form"):
    left, right = st.columns(2)

    with left:
        crop = st.selectbox(
            "Crop",
            ["Wheat", "Chilli", "Potato", "Carrot", "Tomato"]
        )
        soil = st.selectbox(
            "Soil type",
            [
                "Black Soil", "Red Soil", "Clay Soil", "Sandy Soil",
                "Loam Soil", "Alluvial Soil", "Chalky Soil"
            ]
        )
        stage = st.selectbox(
            "Seedling stage",
            [
                "Germination",
                "Seedling Stage",
                "Vegetative Growth / Root or Tuber Development",
                "Flowering",
                "Pollination",
                "Fruit/Grain/Bulb Formation",
                "Maturation",
                "Harvest"
            ]
        )

    with right:
        moi = st.slider("MOI (1–100)", 1, 100, 45)
        temp = st.slider("Temperature (°C)", 13, 46, 28)
        humidity = st.slider("Humidity (%)", 15, 91, 65)

    submitted = st.form_submit_button(
        "Predict irrigation requirement",
        type="primary",
        use_container_width=True
    )

if submitted:
    row = pd.DataFrame([{
        "crop ID": crop,
        "soil_type": soil,
        "Seedling Stage": stage,
        "MOI": moi,
        "temp": temp,
        "humidity": humidity
    }])

    try:
        prediction = int(model.predict(row)[0])
        st.session_state["last_input"] = row
        st.session_state["last_prediction"] = prediction

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)[0]
            classes = list(model.classes_)
            st.session_state["last_probabilities"] = {
                int(class_id): float(prob)
                for class_id, prob in zip(classes, probabilities)
            }
        else:
            st.session_state["last_probabilities"] = None

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

# Keep the most recent prediction visible after Streamlit reruns.
if "last_prediction" in st.session_state:
    prediction = st.session_state["last_prediction"]
    input_row = st.session_state["last_input"]
    probabilities = st.session_state.get("last_probabilities")

    st.divider()
    st.header("Prediction result")

    predicted_label = labels.get(prediction, f"Class {prediction}")
    if prediction == 1:
        st.success(f"🌿 {predicted_label}")
    elif prediction == 0:
        st.info(f"ℹ️ {predicted_label}")
    else:
        st.warning(f"⚠️ {predicted_label}")

    result_col, confidence_col = st.columns(2)
    with result_col:
        st.metric("Predicted class", prediction)
    with confidence_col:
        if probabilities:
            confidence = probabilities.get(prediction, 0.0)
            st.metric("Model confidence", f"{confidence:.1%}")
        else:
            st.metric("Model confidence", "Not available")

    st.subheader("Your input summary")
    summary = input_row.rename(columns={
        "crop ID": "Crop",
        "soil_type": "Soil type",
        "Seedling Stage": "Growth stage",
        "MOI": "MOI",
        "temp": "Temperature (°C)",
        "humidity": "Humidity (%)"
    }).T.reset_index()
    summary.columns = ["Input", "Value"]
    st.dataframe(summary, hide_index=True, use_container_width=True)

    if probabilities:
        st.subheader("Prediction probability graph")
        probability_rows = [
            {
                "Class": f"{class_id} — {labels.get(class_id, 'Unknown class')}",
                "Probability (%)": round(probability * 100, 2)
            }
            for class_id, probability in probabilities.items()
        ]
        probability_df = pd.DataFrame(probability_rows).sort_values(
            "Probability (%)", ascending=False
        )
        st.bar_chart(
            probability_df.set_index("Class"),
            y="Probability (%)",
            use_container_width=True
        )

        st.subheader("Class-wise probability table")
        st.dataframe(
            probability_df,
            hide_index=True,
            use_container_width=True
        )
    else:
        st.info(
            "This model does not expose class probabilities, so a confidence "
            "graph cannot be generated from it."
        )

    st.subheader("Prediction truth / evaluation")
    st.write(
        "The actual correct label for this new input is unknown. A true "
        "actual-versus-predicted comparison is only possible when a labelled "
        "test record is available."
    )

    confusion_path = ROOT / "reports" / "confusion_matrix.csv"
    if confusion_path.exists():
        try:
            confusion = pd.read_csv(confusion_path, index_col=0)
            st.caption("Confusion matrix from the held-out test dataset")
            st.dataframe(confusion, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not read the saved confusion matrix: {exc}")
    else:
        st.info(
            "No saved confusion_matrix.csv was found in reports/. "
            "The app will not invent actual labels or test results."
        )

    st.warning(
        "Important: this model predicts a category, not litres of water or "
        "an irrigation duration. Validate predictions with real field "
        "measurements before making irrigation decisions."
    )

with st.expander("About this model"):
    st.write("The saved model includes preprocessing and the classifier.")
    if metadata:
        st.write(
            f"Training records after deduplication: "
            f"{metadata.get('training_rows_after_deduplication', 'Not recorded')}"
        )
        st.write(
            f"Target column: {metadata.get('target_column', 'result')}"
        )
    st.caption(
        "Class 2 is shown with a provisional description. Confirm its exact "
        "meaning from the dataset source before using the application in practice."
    )

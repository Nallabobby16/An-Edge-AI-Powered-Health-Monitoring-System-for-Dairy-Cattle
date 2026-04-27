import pandas as pd
import streamlit as st

from utils import (
    ENCODER_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    format_label,
    health_message,
    load_artifact,
)


st.set_page_config(page_title="Cattle Health Predictor", layout="centered")


@st.cache_resource
def load_model_assets():
    model = load_artifact(MODEL_PATH)
    encoder = load_artifact(ENCODER_PATH)
    metrics = load_artifact(METRICS_PATH) if METRICS_PATH.exists() else {}
    return model, encoder, metrics


def predict_health(model, encoder, values):
    prediction = model.predict(values)[0]
    predicted_class = encoder.inverse_transform([prediction])[0]
    probabilities = model.predict_proba(values)[0]
    confidence = float(probabilities.max())
    return predicted_class, confidence


def main():
    st.title("Cattle Health Status Prediction")
    st.write("Enter vital and environmental readings to estimate cattle health status.")

    try:
        model, encoder, metrics = load_model_assets()
    except FileNotFoundError:
        st.error("Model files were not found. Run `python train_model.py` first.")
        st.stop()
    except Exception as exc:
        st.error(f"Could not load model artifacts: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Model Info")
        st.write(f"Best model: **{metrics.get('best_model', 'Not available')}**")
        accuracy = metrics.get("accuracy")
        f1_score = metrics.get("f1_weighted")
        st.metric("Accuracy", f"{accuracy:.2%}" if accuracy is not None else "N/A")
        st.metric("Weighted F1", f"{f1_score:.2%}" if f1_score is not None else "N/A")
        st.caption("Predictions are decision-support signals and do not replace veterinary diagnosis.")

    col1, col2 = st.columns(2)
    with col1:
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=20.0, max_value=180.0, value=75.0, step=1.0)
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
    with col2:
        temperature = st.number_input("Temperature (°C)", min_value=30.0, max_value=45.0, value=38.5, step=0.1)
        respiratory_rate = st.number_input(
            "Respiratory Rate (breaths/min)",
            min_value=5.0,
            max_value=80.0,
            value=25.0,
            step=1.0,
        )

    values = pd.DataFrame(
        [[heart_rate, temperature, humidity, respiratory_rate]],
        columns=FEATURE_COLUMNS,
    )

    if st.button("Predict", type="primary", use_container_width=True):
        try:
            predicted_class, confidence = predict_health(model, encoder, values)
            st.subheader(format_label(predicted_class))
            st.success(health_message(predicted_class))
            st.progress(confidence)
            st.write(f"Probability confidence: **{confidence:.2%}**")

            probability_map = {
                format_label(label): prob for label, prob in zip(encoder.classes_, model.predict_proba(values)[0])
            }
            st.bar_chart(pd.DataFrame.from_dict(probability_map, orient="index", columns=["Probability"]))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()

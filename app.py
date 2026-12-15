"""Streamlit web app for AI-Based Brain Tumor MRI Classification with Grad-CAM."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    DISCLAIMER_TEXT,
    MODEL_CONFIGS,
    REPORTS_DIR,
    get_device,
)
from src.evaluate import load_checkpoint
from src.gradcam import predict_with_gradcam

st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    layout="wide",
)


@st.cache_resource
def _get_cached_model(model_name: str):
    device = get_device()
    model = load_checkpoint(model_name, device=device)
    return model, device


def main() -> None:
    st.title("AI-Based Brain Tumor Classification from MRI Scans")
    st.warning(DISCLAIMER_TEXT)

    with st.sidebar:
        st.header("Configuration")
        model_options = {
            MODEL_CONFIGS["efficientnet_b0"]["display_name"]: "efficientnet_b0",
            MODEL_CONFIGS["scratch_cnn"]["display_name"]: "scratch_cnn",
        }
        selected_label = st.selectbox("Select Model", list(model_options.keys()))
        model_name = model_options[selected_label]

        alpha = st.slider(
            "Grad-CAM Overlay Opacity",
            min_value=0.1,
            max_value=0.8,
            value=0.45,
            step=0.05,
        )

        ckpt_path = MODEL_CONFIGS[model_name]["checkpoint_path"]
        if ckpt_path.is_file():
            st.success(f"Checkpoint loaded: `{ckpt_path.name}`")
        else:
            st.error(
                f"Checkpoint not found at `{ckpt_path}`. "
                "Train the model first via `python -m src.train` or `notebooks/train_colab.ipynb`."
            )

    tab_predict, tab_eval = st.tabs(["MRI Prediction & Grad-CAM", "Model Evaluation"])

    with tab_predict:
        uploaded_file = st.file_uploader(
            "Upload a 2D Brain MRI Slice (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is None:
            st.info("Upload a 2D MRI slice to view the predicted class, confidence scores, and Grad-CAM heatmap.")
        else:
            image = Image.open(uploaded_file).convert("RGB")
            if not ckpt_path.is_file():
                st.image(image, caption="Uploaded MRI Slice", width=350)
                st.stop()

            model, device = _get_cached_model(model_name)
            with st.spinner("Running inference and computing Grad-CAM..."):
                pred_class, probs, overlay = predict_with_gradcam(
                    model=model,
                    model_name=model_name,
                    pil_image=image,
                    device=device,
                    alpha=alpha,
                )

            col_pred, col_chart = st.columns([1, 2])
            with col_pred:
                st.metric(
                    label="Predicted Class",
                    value=CLASS_DISPLAY_NAMES[pred_class],
                )
                st.metric(
                    label="Confidence",
                    value=f"{probs[pred_class]:.1%}",
                )

            with col_chart:
                prob_df = pd.DataFrame(
                    {
                        "Class": [CLASS_DISPLAY_NAMES[c] for c in CLASS_NAMES],
                        "Confidence": [probs[c] for c in CLASS_NAMES],
                    }
                ).set_index("Class")
                st.bar_chart(prob_df)

            col_orig, col_cam = st.columns(2)
            with col_orig:
                st.subheader("Original MRI Slice")
                st.image(image, use_container_width=True)
            with col_cam:
                st.subheader("Grad-CAM Heatmap Overlay")
                st.image(overlay, use_container_width=True)

    with tab_eval:
        comparison_csv = REPORTS_DIR / "model_comparison.csv"
        if comparison_csv.is_file():
            st.subheader("Side-by-Side Model Comparison (Test Set)")
            st.dataframe(pd.read_csv(comparison_csv), use_container_width=True)

            cm_cols = st.columns(2)
            for idx, m_name in enumerate(["scratch_cnn", "efficientnet_b0"]):
                cm_img = REPORTS_DIR / f"{m_name}_confusion_matrix.png"
                if cm_img.is_file():
                    with cm_cols[idx]:
                        st.image(str(cm_img), use_container_width=True)
        else:
            st.info(
                "No evaluation report found yet. Run `python -m src.evaluate` after training "
                "to populate model comparison metrics and confusion matrices."
            )


if __name__ == "__main__":
    main()

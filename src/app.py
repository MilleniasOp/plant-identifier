"""Upload-and-predict interface.

Run from the project folder:  python -m streamlit run src/app.py
"""
import io

import pandas as pd
import streamlit as st
from PIL import Image

from config import CLASS_NAMES
from predict_baseline import predict_baseline
from predict_cnn import predict_cnn


def pretty(name):
    return name.replace("_", " ").title()


def show_result(column, title, result):
    with column:
        st.subheader(title)
        st.metric("Predicted plant", pretty(result["class_name"]))
        st.write(f"Model confidence score: {result['confidence']:.1%}")
        scores = pd.DataFrame(
            {"score": result["scores"]},
            index=[pretty(name) for name in CLASS_NAMES],
        )
        st.bar_chart(scores)


st.set_page_config(page_title="ChloroPhylter")
st.title("ChloroPhylter")
st.write(
    "Upload a photo of a single leaf. The models only know these plants: "
    + ", ".join(pretty(name) for name in CLASS_NAMES)
    + "."
)

uploaded = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    data = uploaded.getvalue()

    try:
        Image.open(io.BytesIO(data)).load()  # make sure it really is an image
    except (OSError, ValueError):
        st.error("That file could not be read as an image. Try another one.")
        st.stop()

    st.image(data, width=300)

    cnn_column, baseline_column = st.columns(2)
    show_result(cnn_column, "CNN", predict_cnn(io.BytesIO(data)))
    show_result(baseline_column, "Baseline", predict_baseline(io.BytesIO(data)))

    st.caption(
        "A leaf from any other plant is still given one of the five names. "
        "The models were trained on controlled PlantVillage photos, so real-world "
        "photos may be less accurate. A confidence score is not a guarantee."
    )

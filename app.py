"""
EcoVision AI — waste material image classifier.
Place keras_model.h5 and labels.txt beside this file.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "keras_model.h5"
LABELS_PATH = BASE_DIR / "labels.txt"

st.set_page_config(page_title="EcoVision AI", page_icon="♻️", layout="wide")

GUIDES = {
    "plastic": ("♻️", "Check the resin/recycling symbol and local collection rules. Empty and rinse containers; keep hazardous chemical containers separate."),
    "paper": ("📄", "Keep paper clean and dry. Flatten cardboard. Greasy or food-soiled paper may not belong in ordinary paper recycling."),
    "metal": ("🥫", "Empty and rinse cans. Separate batteries and pressurised containers; use designated collection points for those items."),
    "glass": ("🍾", "Empty and rinse glass. Separate by local rules; broken glass should be safely wrapped and handled according to local guidance."),
}


def read_labels():
    indexed = {}
    with LABELS_PATH.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                index, label = line.split(maxsplit=1)
                indexed[int(index)] = label.strip()
    return [indexed[i] for i in sorted(indexed)]


def guide_for(label):
    key = label.lower()
    for category, guide in GUIDES.items():
        if category in key:
            return guide
    return ("🌱", "Check your municipality's waste-sorting rules before disposal. This model predicts a material category, not local recyclability.")


# Teachable Machine H5 files may store "groups": 1 in DepthwiseConv2D
# configs. Keras versions that do not expose this argument reject the model.
# For depthwise convolution, groups=1 is redundant; remove it only while
# reconstructing this layer from the saved config.
def patch_depthwise_config_compatibility():
    layer_class = tf.keras.layers.DepthwiseConv2D
    if getattr(layer_class, "_ecovision_groups_patch", False):
        return

    original_from_config = layer_class.from_config.__func__

    @classmethod
    def compatible_from_config(cls, config):
        config = dict(config)
        config.pop("groups", None)
        return original_from_config(cls, config)

    layer_class.from_config = compatible_from_config
    layer_class._ecovision_groups_patch = True


@st.cache_resource(show_spinner="Loading EcoVision AI model…")
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("keras_model.h5 was not found beside app.py.")
    if not LABELS_PATH.is_file():
        raise FileNotFoundError("labels.txt was not found beside app.py.")

    patch_depthwise_config_compatibility()
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    labels = read_labels()
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]
    output_count = int(output_shape[-1])
    if len(labels) != output_count:
        raise ValueError(
            f"Model has {output_count} output classes but labels.txt has "
            f"{len(labels)} labels. Make sure labels.txt belongs to this model."
        )
    return model, labels


def preprocess(image):
    image = ImageOps.fit(
        image.convert("RGB"),
        (224, 224),
        method=Image.Resampling.LANCZOS,
    )
    array = np.asarray(image, dtype=np.float32)
    array = (array / 127.5) - 1.0
    return np.expand_dims(array, axis=0)


def classify(image, bundle):
    model, labels = bundle
    scores = np.asarray(model.predict(preprocess(image), verbose=0))[0].astype(float)
    return {labels[i]: float(scores[i]) for i in range(len(labels))}


st.markdown(
    """
    <style>
    .main {background: linear-gradient(180deg,#f4fbf5 0%,#ffffff 48%);}
    .hero {padding:1.3rem 1.5rem;border-radius:18px;
           background:linear-gradient(110deg,#0d563d,#3b9b68);color:white;}
    .hero h1 {color:white;margin:0;font-size:2.2rem;}
    .hero p {color:#e5fff0;margin:.45rem 0 0 0;}
    div[data-testid="stMetric"] {background:#f2faf4;padding:14px;
           border-radius:14px;border:1px solid #d9ecdf;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>♻️ EcoVision AI</h1>'
    '<p>See it. Sort it. Sustain it. — AI-assisted waste material recognition</p></div>',
    unsafe_allow_html=True,
)
st.write(
    "Upload a waste-item photo or use your camera to estimate its material "
    "category and view practical sorting guidance."
)

st.sidebar.header("Model settings")
threshold = st.sidebar.slider(
    "Display threshold", 0.0, 1.0, 0.70, 0.05,
    help="A user-adjustable display threshold only. It is not a calibrated guarantee or an out-of-distribution detector.",
)
st.sidebar.caption("Model: Google Teachable Machine → TensorFlow/Keras (.h5)")
st.sidebar.caption("Classes are read from labels.txt.")

try:
    bundle = load_model()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.info(
        "Check that keras_model.h5 and labels.txt are beside app.py. "
        "If the problem continues, share the complete terminal traceback."
    )
    st.stop()

model, labels = bundle
with st.sidebar:
    st.markdown("**Current classes**")
    st.write(", ".join(labels))
    st.markdown("---")
    st.caption(
        "Privacy: uploaded images are processed for prediction and are not "
        "written to project files by this app."
    )

tab_upload, tab_camera, tab_about = st.tabs(
    ["📁 Upload image", "📸 Camera", "ℹ️ About"]
)
image_source = None
source_name = None

with tab_upload:
    uploaded = st.file_uploader(
        "Choose a JPG, JPEG or PNG image", type=["jpg", "jpeg", "png"]
    )
    if uploaded is not None:
        image_source, source_name = uploaded, uploaded.name

with tab_camera:
    camera = st.camera_input("Take a photograph of one waste item")
    if camera is not None:
        image_source, source_name = camera, "camera_capture.jpg"

with tab_about:
    st.subheader("What EcoVision AI does")
    st.write(
        "The model predicts one of the material classes represented in its "
        "training dataset. It does not identify every object, determine "
        "contamination, or replace local recycling regulations."
    )
    st.info(
        "For the best demonstration, photograph one clearly visible item "
        "against a simple background with good lighting."
    )

if image_source is None:
    st.info("Choose an image in the Upload or Camera tab to begin.")
    st.stop()

try:
    image = Image.open(image_source).convert("RGB")
except Exception:
    st.error("The selected file could not be decoded as an image. Please try a valid JPG or PNG.")
    st.stop()

with st.spinner("Analysing image…"):
    probabilities = classify(image, bundle)

top_label = max(probabilities, key=probabilities.get)
confidence = probabilities[top_label]
verdict = top_label if confidence >= threshold else "Not sure — retake or inspect manually"

left, right = st.columns([1, 1.2], gap="large")
with left:
    st.image(image, caption=source_name, use_container_width=True)
with right:
    st.subheader("AI prediction")
    st.metric("Predicted material", verdict, f"{confidence * 100:.1f}% model score")
    st.progress(min(max(confidence, 0.0), 1.0))
    if confidence < threshold:
        st.warning("The top score is below your selected display threshold. Do not rely on this prediction.")
    else:
        st.success("The top class exceeds the selected display threshold. This does not prove the input belongs to a known class.")
    st.markdown("**Class score distribution**")
    score_frame = pd.DataFrame({"Model score": probabilities}).sort_values(
        "Model score", ascending=False
    )
    st.bar_chart(score_frame)
    emoji, advice = guide_for(top_label)
    st.markdown(f"### {emoji} Sorting guidance: {top_label}")
    st.write(advice)
    st.caption("Guidance is general. Local council and facility rules take precedence.")

if "history" not in st.session_state:
    st.session_state.history = []
st.session_state.history.insert(
    0,
    {
        "time": datetime.now().strftime("%H:%M:%S"),
        "image": source_name,
        "prediction": top_label,
        "score": round(confidence, 4),
        "display": verdict,
    },
)
st.subheader("This session")
st.dataframe(
    pd.DataFrame(st.session_state.history[:10]),
    use_container_width=True,
    hide_index=True,
)
csv_data = pd.DataFrame(st.session_state.history).to_csv(index=False).encode("utf-8")
st.download_button(
    "Download session predictions (CSV)",
    csv_data,
    file_name="ecovision_session.csv",
    mime="text/csv",
)
st.caption(
    "No images are saved by the application. Session history is temporary "
    "and clears when the session ends."
)

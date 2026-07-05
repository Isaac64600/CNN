import sys
from pathlib import Path

import torch
import streamlit as st
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from core import (
    config,
    data_processing,
    model_utils,
    autoencoder,
    image_similarity,
    database,
)

st.set_page_config(page_title="Prediction", page_icon="🔮", layout="wide")
st.title("🔮 Prediction & Analysis")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Loading classifier…")
def load_classifier():
    ckpts = sorted(config.MODELS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    ckpts = [p for p in ckpts if p.name != "autoencoder.pt"]
    if not ckpts:
        return None, None, None
    model, class_names = model_utils.load_model(str(ckpts[0]), device=DEVICE)
    extractor = image_similarity.build_feature_extractor(model).to(DEVICE)
    return model, class_names, extractor


@st.cache_resource(show_spinner="Loading OOD autoencoder…")
def load_autoencoder():
    ae_path = config.MODELS_DIR / "autoencoder.pt"
    if not ae_path.exists():
        return None, None
    return autoencoder.load_autoencoder(str(ae_path), device=DEVICE)


@st.cache_resource(show_spinner="Connecting to vector DB…")
def load_image_collection():
    try:
        client = database.get_client()
        col = database.get_or_create_image_collection(client)
        return col if col.count() > 0 else None
    except Exception as exc:
        st.session_state["_db_error"] = str(exc)
        return None


model, class_names, extractor = load_classifier()
ae_model, ae_threshold = load_autoencoder()
collection = load_image_collection()

if model is None:
    st.warning(
        "No trained classifier found in `models/`. Train one on the **Training** page first."
    )
    st.stop()

uploaded = st.file_uploader("Upload a wound image", type=["png", "jpg", "jpeg", "bmp"])
if uploaded is None:
    st.info("👆 Upload an image to run the pipeline.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
eval_tf = data_processing.build_transforms(train=False)
image_tensor = eval_tf(image)

left, right = st.columns([1, 2])
left.image(image, caption="Uploaded image", width="stretch")

with right:
    st.subheader("STEP 1 — Out-of-domain check 🛡️")
    if ae_model is None or ae_threshold is None:
        st.caption("⚠️ OOD autoencoder not available — skipping the guardrail.")
    else:
        is_ood, score = autoencoder.is_out_of_domain(ae_model, image_tensor, ae_threshold, DEVICE)
        st.metric("Anomaly score", f"{score:.4f}", help=f"Threshold = {ae_threshold:.4f}")
        if is_ood:
            st.error(
                "🚨 **Out-of-domain image.** This doesn't look like a wound the model "
                "knows — refusing to classify."
            )
            st.stop()
        st.success("✅ In-domain — proceeding to classification.")

    st.subheader("STEP 2 — Diagnosis 🩺")
    label, confidence, top_k = model_utils.predict_image(model, image_tensor, class_names, top_k=3)
    st.metric("Prediction", label, f"{confidence:.1%} confidence")

    st.caption("Top-3 probabilities")
    for name, prob in top_k:
        st.progress(min(max(prob, 0.0), 1.0), text=f"{name} — {prob:.1%}")

st.subheader("Similar past cases 🔎")
if collection is None:
    st.caption(
        "⚠️ Vector database is empty or unavailable — index the dataset embeddings "
        "to enable similarity search (Exercise 2.2)."
    )
else:
    query_vec = image_similarity.extract_embedding(extractor, image_tensor, DEVICE, normalize=True)
    results = database.search_similar(collection, query_vec, k=config.TOP_K_SIMILAR)
    cols = st.columns(len(results) or 1)
    for col, (meta, sim) in zip(cols, results):
        img_path = meta.get("image_path")
        if img_path and Path(img_path).exists():
            col.image(Image.open(img_path).convert("RGB"), width="stretch")
        col.caption(f"**{meta.get('class', '?')}**\nsim = {sim:.3f}")

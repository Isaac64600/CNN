import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

from core import config, data_processing

st.set_page_config(page_title="Wound-AI", page_icon="🩺", layout="wide")


@st.cache_data(show_spinner=False)
def load_dataset_stats():
    try:
        counts = {}
        for class_dir in sorted(p for p in config.RAW_DATA_DIR.iterdir() if p.is_dir()):
            counts[class_dir.name] = sum(1 for _ in class_dir.glob("*") if _.is_file())
        if not counts:
            return None
        return counts
    except FileNotFoundError:
        return None


st.title("🩺 Wound-AI — Medical Wound Image Assistant")
st.markdown(
    "An AI assistant that classifies wound photos, **refuses** out-of-domain images, "
    "finds similar past cases, and (optionally) recommends treatments with explanations."
)

stats = load_dataset_stats()
col1, col2, col3 = st.columns(3)
if stats is not None:
    col1.metric("🖼️ Images", f"{sum(stats.values()):,}")
    col2.metric("🏷️ Classes", len(stats))
else:
    col1.metric("🖼️ Images", "—")
    col2.metric("🏷️ Classes", "—")
    st.warning(
        f"No dataset found under `{config.RAW_DATA_DIR}`. "
        "Download the wound dataset into `data/raw/` (one subfolder per class)."
    )

model_path = next(config.MODELS_DIR.glob("*.pt"), None)
col3.metric("🧠 Trained model", "✅ available" if model_path else "— not trained yet")

st.header("🗺️ How it works")
st.markdown(
    """
1. **OOD guardrail** — an autoencoder asks *"does this image belong to my world?"*
   before anything else. A photo of a cat is rejected, not diagnosed.
2. **Classification** — a CNN predicts the wound type with a confidence score.
3. **Explainability** — Grad-CAM shows *where* the model looked.
4. **Similar cases** — embeddings + a vector DB return the most similar past wounds.
5. **Recommendation** *(optional)* — a local LLM + RAG suggests treatment protocols.
"""
)
st.code(
    "Upload → [STEP 1] OOD filter → if OOD: 🚨 stop\n"
    "                            → else  [STEP 2] classify → Grad-CAM + similar cases + RAG",
    language="text",
)

st.info("👈 Use the sidebar to explore the dataset, train a model, or run a prediction.")

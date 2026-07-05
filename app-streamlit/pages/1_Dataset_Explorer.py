import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from core import config, data_processing

st.set_page_config(page_title="Dataset Explorer", page_icon="🔍", layout="wide")
st.title("🔍 Dataset Explorer")


@st.cache_data(show_spinner="Scanning dataset…")
def get_exploration():
    return data_processing.explore_dataset()


if not config.RAW_DATA_DIR.exists() or not any(config.RAW_DATA_DIR.iterdir()):
    st.warning(
        f"No dataset found under `{config.RAW_DATA_DIR}`. "
        "Download the wound dataset into `data/raw/` (one subfolder per class)."
    )
    st.stop()

info = get_exploration()
counts = info["counts"]

c1, c2, c3 = st.columns(3)
c1.metric("🖼️ Total images", f"{sum(counts.values()):,}")
c2.metric("🏷️ Classes", len(counts))
c3.metric("📐 Input size (model)", f"{config.IMAGE_SIZE}×{config.IMAGE_SIZE}")

total = sum(counts.values())
train_n = int(config.TRAIN_RATIO * total)
val_n = int(config.VAL_RATIO * total)
test_n = total - train_n - val_n
st.caption(
    f"Split — train **{train_n}** ({config.TRAIN_RATIO:.0%}) · "
    f"val **{val_n}** ({config.VAL_RATIO:.0%}) · "
    f"test **{test_n}** ({config.TEST_RATIO:.0%})"
)

st.header("Class distribution")
fig, _ = data_processing.plot_class_distribution(counts)
st.pyplot(fig)

least, most = min(counts.values()), max(counts.values())
if most > 0 and least / most < 0.5:
    st.warning(
        f"⚠️ Class imbalance detected (smallest class has {least} images, largest {most}). "
        "Consider augmentation / class weighting (Exercise 1.2)."
    )

st.header("Example images")
n_examples = st.slider("Examples per class", 1, 6, 4)
for class_name in sorted(counts):
    st.subheader(class_name)
    files = [p for p in (config.RAW_DATA_DIR / class_name).glob("*") if p.is_file()]
    cols = st.columns(n_examples)
    for col, img_path in zip(cols, files[:n_examples]):
        try:
            col.image(Image.open(img_path).convert("RGB"), width="stretch")
        except Exception:
            col.caption(f"⚠️ could not read {img_path.name}")

import sys
from pathlib import Path

import torch
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from core import config, data_processing, model_utils

st.set_page_config(page_title="Training", page_icon="🏋️", layout="wide")
st.title("🏋️ Train a model")

st.markdown(
    f"Runs are logged to MLflow. Open the dashboard at "
    f"[{config.MLFLOW_TRACKING_URI}]({config.MLFLOW_TRACKING_URI}) to compare them."
)

if not config.RAW_DATA_DIR.exists() or not any(config.RAW_DATA_DIR.iterdir()):
    st.warning(f"No dataset under `{config.RAW_DATA_DIR}` — add images to `data/raw/` first.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    architecture = st.selectbox("Architecture", ["resnet50", "efficientnet_b0", "vgg16"])
    epochs = st.slider("Epochs", 1, 50, 10)
    batch_size = st.select_slider("Batch size", options=[8, 16, 32, 64], value=config.BATCH_SIZE)
with col2:
    lr = st.select_slider(
        "Learning rate", options=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2], value=config.LEARNING_RATE,
        format_func=lambda v: f"{v:.0e}",
    )
    freeze = st.checkbox("Freeze backbone (transfer learning)", value=True)
    weighted = st.checkbox("Weighted sampler (rebalance classes)", value=True)

run_name = st.text_input("Run name", value=f"{architecture}_e{epochs}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.caption(f"Device: **{device}**")

if st.button("🚀 Train", type="primary"):
    with st.spinner("Preparing data…"):
        train_ds, val_ds, test_ds = data_processing.get_datasets()
        train_loader, val_loader, _ = data_processing.make_dataloaders(
            train_ds, val_ds, test_ds, use_weighted_sampler=weighted
        )
        model = model_utils.build_model(
            architecture=architecture,
            num_classes=config.NUM_CLASSES,
            pretrained=True,
            freeze_backbone=freeze,
        )

    cfg = {
        "architecture": architecture,
        "num_epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": config.WEIGHT_DECAY,
        "device": str(device),
        "freeze_backbone": freeze,
        "weighted_sampler": weighted,
    }

    with st.spinner(f"Training {architecture} for up to {epochs} epochs…"):
        model, history = model_utils.train_model(
            model, train_loader, val_loader, cfg, run_name=run_name
        )

    st.success("✅ Training complete.")

    c1, c2 = st.columns(2)
    c1.metric("Best val loss", f"{min(history['val_loss']):.4f}")
    c2.metric("Best val accuracy", f"{max(history['val_acc']):.2%}")

    st.pyplot(model_utils.plot_training_curves(history))

    save_path = config.MODELS_DIR / f"{run_name}.pt"
    model_utils.save_model(model, data_processing.get_class_names(), cfg, str(save_path))
    st.info(f"💾 Saved model to `{save_path}`")

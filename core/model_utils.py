import copy
import os

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow

from core import config


def build_model(architecture="resnet50", num_classes=None, pretrained=True, freeze_backbone=True):


    if num_classes is None:
        num_classes = config.NUM_CLASSES

    if architecture == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
    elif architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
    elif architecture == "vgg16":
        weights = models.VGG16_Weights.DEFAULT if pretrained else None
        model = models.vgg16(weights=weights)
        in_features = model.classifier[-1].in_features
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    if architecture == "resnet50":
        model.fc = nn.Linear(in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    running_loss = 0.0
    correct = 0
    total = 0

    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            running_loss += loss.item() * x.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())

    return running_loss / total, correct / total, all_preds, all_labels


def train_model(model, train_loader, val_loader, config_dict, run_name=None):
    device = config_dict.get("device", config.DEVICE)
    model.to(device)

    class_weights = config_dict.get("class_weights")
    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = CrossEntropyLoss(weight=class_weights)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=config_dict.get("lr", config.LEARNING_RATE),
        weight_decay=config_dict.get("weight_decay", config.WEIGHT_DECAY),
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state, epochs_no_improve = float("inf"), None, 0
    num_epochs = config_dict.get("num_epochs", config.NUM_EPOCHS)
    patience = config_dict.get("patience", config.EARLY_STOPPING_PATIENCE)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_CLASSIFIER)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(config_dict)
        for epoch in range(num_epochs):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)

            if val_loss < best_val:
                best_val = val_loss
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def plot_training_curves(history, save_path=None):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 5))

    ax_loss.plot(epochs, history["train_loss"], "o-", label="train")
    ax_loss.plot(epochs, history["val_loss"], "o-", label="val")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    ax_acc.plot(epochs, history["train_acc"], "o-", label="train")
    ax_acc.plot(epochs, history["val_acc"], "o-", label="val")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def build_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return cm, fig


def classification_summary(y_true, y_pred, class_names):
    labels = list(range(len(class_names)))
    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )


def save_model(model, class_names, train_config, path):
    arch = train_config.get("architecture", train_config.get("arch", "resnet50"))

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    checkpoint = {
        "state_dict": model.state_dict(),
        "class_names": class_names,
        "num_classes": len(class_names),
        "arch": arch,
        "input_size": train_config.get("input_size", config.IMAGE_SIZE),
        "config": train_config,
    }
    torch.save(checkpoint, path)
    return path


def load_model(path, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(path, map_location=device)

    model = build_model(
        architecture=checkpoint["arch"],
        num_classes=checkpoint["num_classes"],
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint["class_names"]


def predict_image(model, image_tensor, class_names, top_k=3):
    device = next(model.parameters()).device
    k = min(top_k, len(class_names))

    model.eval()
    with torch.no_grad():
        x = image_tensor.unsqueeze(0).to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    top_probs, top_idx = torch.topk(probs, k)
    top_k_list = [(class_names[i], float(p)) for p, i in zip(top_probs.tolist(), top_idx.tolist())]

    predicted_label, confidence = top_k_list[0]
    return predicted_label, confidence, top_k_list

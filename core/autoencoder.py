import copy
import os

import mlflow
import torch, torch.nn as nn
import numpy as np

from core import config


class ConvAutoencoder(nn.Module):


    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def _run_ae_epoch(model, loader, criterion, device, optimizer=None):

    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss, total = 0.0, 0
    with torch.set_grad_enabled(is_train):
        for batch in loader:

            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device)

            if is_train:
                optimizer.zero_grad()
            reconstruction = model(x)
            loss = criterion(reconstruction, x)
            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * x.size(0)
            total += x.size(0)

    return running_loss / total


def train_autoencoder(model, train_loader, config_dict, run_name=None, val_loader=None):

    device = config_dict.get("device", config.DEVICE)
    model = model.to(device)

    criterion = nn.MSELoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        params,
        lr=config_dict.get("lr", config.LEARNING_RATE),
        weight_decay=config_dict.get("weight_decay", config.WEIGHT_DECAY),
    )

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, epochs_no_improve = float("inf"), None, 0
    num_epochs = config_dict.get("num_epochs", config.NUM_EPOCHS)
    patience = config_dict.get("patience", config.EARLY_STOPPING_PATIENCE)
    monitor_loader = val_loader if val_loader is not None else train_loader

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_AUTOENCODER)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(config_dict)
        for epoch in range(num_epochs):
            train_loss = _run_ae_epoch(model, train_loader, criterion, device, optimizer)
            val_loss = _run_ae_epoch(model, monitor_loader, criterion, device)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)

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


def reconstruction_error(model, image_tensor, device):


    model = model.to(device)
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        reconstruction = model(image_tensor)
        score = torch.mean((reconstruction - image_tensor) ** 2)
        return score.item()


def calibrate_threshold(model, val_loader, device, percentile=95):

    error = []
    for batch in val_loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        for image in x:
            error.append(reconstruction_error(model, image, device))

    threshold = float(np.percentile(error, percentile))
    return threshold

def is_out_of_domain(model, image_tensor, threshold, device):


    score = reconstruction_error(model, image_tensor, device)
    is_ood = score >= threshold

    return is_ood, score


def _infer_latent_dim(model):
    latent_dim = None
    for layer in model.encoder:
        if isinstance(layer, nn.Conv2d):
            latent_dim = layer.out_channels
    return latent_dim


def save_autoencoder(model, threshold, path, config_dict=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "latent_dim": _infer_latent_dim(model),
        "threshold": threshold,
        "config": config_dict or {},
    }
    torch.save(checkpoint, path)
    return path


def load_autoencoder(path, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(path, map_location=device)
    model = ConvAutoencoder(latent_dim=checkpoint.get("latent_dim") or 128)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint.get("threshold", config.OOD_THRESHOLD)

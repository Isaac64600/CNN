"""Entraîne l'auto-encodeur convolutif (garde-fou OOD), calibre son seuil de
détection d'anomalie, puis le sauvegarde dans ``models/autoencoder.pt`` pour
l'application Streamlit (livrable L5).

Exemples :
    python scripts/train_autoencoder.py
    python scripts/train_autoencoder.py --epochs 40 --lr 5e-4 --percentile 97

⚠️ Le serveur MLflow doit tourner (l'entraînement journalise vers l'URI de suivi
   défini dans core/config.py). Voir scripts/run_mlflow.bat.
"""

import argparse
import sys
from pathlib import Path

# Force la sortie en UTF-8 : sinon les emojis émis par MLflow (« 🏃 View run… »)
# font planter le script sur une console Windows cp1252 (UnicodeEncodeError).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))

from core import config, data_processing, autoencoder


def train_and_save(epochs, lr, latent_dim, percentile, run_name=None, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"• Device : {device}")

    print("• Préparation des données…")
    train_ds, val_ds, test_ds = data_processing.get_datasets()
    # L'auto-encodeur ne s'entraîne que sur les images (les étiquettes sont ignorées).
    train_loader, val_loader, _ = data_processing.make_dataloaders(train_ds, val_ds, test_ds)
    print(f"  {len(train_ds)} images d'entraînement · {len(val_ds)} de validation")

    model = autoencoder.ConvAutoencoder(latent_dim=latent_dim)

    cfg = {
        "num_epochs": epochs,
        "lr": lr,
        "latent_dim": latent_dim,
        "weight_decay": config.WEIGHT_DECAY,
        "device": str(device),
        "percentile": percentile,
    }
    run_name = run_name or f"autoencoder_l{latent_dim}_e{epochs}"

    print(f"• Entraînement de l'auto-encodeur (jusqu'à {epochs} époques)…")
    model, history = autoencoder.train_autoencoder(
        model, train_loader, cfg, run_name=run_name, val_loader=val_loader
    )
    print(f"  perte de reconstruction finale (val) : {history['val_loss'][-1]:.6f}")

    print(f"• Calibration du seuil OOD (percentile {percentile})…")
    threshold = autoencoder.calibrate_threshold(model, val_loader, device, percentile=percentile)
    print(f"  seuil = {threshold:.6f}")

    out_path = config.MODELS_DIR / "autoencoder.pt"
    autoencoder.save_autoencoder(model, threshold, str(out_path), config_dict=cfg)
    print(f"✅ Auto-encodeur sauvegardé dans {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Entraîne et calibre l'auto-encodeur de détection OOD (L5)."
    )
    parser.add_argument("--epochs", type=int, default=30, help="Nombre maximal d'époques.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taux d'apprentissage.")
    parser.add_argument("--latent-dim", type=int, default=128, help="Dimension du goulot d'étranglement.")
    parser.add_argument("--percentile", type=float, default=95,
                        help="Percentile des erreurs de reconstruction utilisé comme seuil OOD.")
    parser.add_argument("--run-name", default=None, help="Nom du run MLflow.")
    args = parser.parse_args()

    train_and_save(args.epochs, args.lr, args.latent_dim, args.percentile, args.run_name)


if __name__ == "__main__":
    main()

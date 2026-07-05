import argparse
import sys
from pathlib import Path

# Force la sortie en UTF-8 (emojis dans les logs) pour éviter les UnicodeEncodeError
# sur une console Windows cp1252.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch
from torchvision import datasets

sys.path.append(str(Path(__file__).resolve().parent.parent))

from core import config, data_processing, image_similarity, database
from core.model_utils import load_model


def _latest_classifier(models_dir):
    ckpts = [p for p in models_dir.glob("*.pt") if p.name != "autoencoder.pt"]
    if not ckpts:
        return None
    return max(ckpts, key=lambda p: p.stat().st_mtime)


def build_image_index(model_path=None, client=None, device=None, reset=False):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_path is None:
        model_path = _latest_classifier(config.MODELS_DIR)
        if model_path is None:
            raise FileNotFoundError(
                f"No classifier checkpoint found in {config.MODELS_DIR}. "
                "Train a model first (Streamlit Training page or model_utils.train_model)."
            )
    print(f"• Loading classifier: {model_path}")
    model, _ = load_model(str(model_path), device=device)
    extractor = image_similarity.build_feature_extractor(model).to(device)

    print(f"• Scanning images in: {config.RAW_DATA_DIR}")
    dataset = datasets.ImageFolder(config.RAW_DATA_DIR, data_processing.build_transforms(train=False))
    print(f"  {len(dataset)} images across {len(dataset.classes)} classes")

    print("• Extracting embeddings…")
    embeddings, metadatas, ids = image_similarity.extract_all_embeddings(extractor, dataset, device)
    print(f"  embeddings: {embeddings.shape}")

    if client is None:
        client = database.get_client()
    if reset:
        try:
            client.delete_collection(database.IMAGE_COLLECTION)
            print("• Reset: dropped existing collection")
        except Exception:
            pass
    collection = database.get_or_create_image_collection(client)

    n = database.index_embeddings(collection, embeddings, metadatas, ids)
    print(f"✅ Indexed {n} vectors — collection now holds {collection.count()}.")
    return n


def main():
    parser = argparse.ArgumentParser(description="Build the image-embedding vector index.")
    parser.add_argument("--model", default=None, help="Path to a classifier checkpoint (.pt).")
    parser.add_argument("--reset", action="store_true", help="Drop and rebuild the collection.")
    args = parser.parse_args()

    model_path = Path(args.model) if args.model else None
    build_image_index(model_path=model_path, reset=args.reset)


if __name__ == "__main__":
    main()

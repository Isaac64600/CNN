import copy

import numpy as np
import torch
import torch.nn as nn


def build_feature_extractor(model):
    extractor = copy.deepcopy(model)

    if hasattr(extractor, "fc"):
        extractor.fc = nn.Identity()
    elif hasattr(extractor, "classifier"):
        if isinstance(extractor.classifier, nn.Sequential):
            extractor.classifier[-1] = nn.Identity()
        else:
            extractor.classifier = nn.Identity()
    else:
        raise ValueError(
            "Unknown architecture: expected a `.fc` (ResNet) or `.classifier` "
            "(EfficientNet/VGG) head to replace."
        )

    extractor.eval()
    return extractor


def extract_embedding(feature_extractor, image_tensor, device, normalize=True):
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    with torch.no_grad():
        x = image_tensor.to(device)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        features = feature_extractor(x)
        vec = features.flatten().cpu().numpy().astype(np.float32)

    if normalize:
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
    return vec


def extract_all_embeddings(feature_extractor, dataset, device):
    base, index_map, samples, classes = _resolve_dataset(dataset)

    embeddings, metadatas, ids = [], [], []
    for position in range(len(dataset)):
        image_tensor, _ = dataset[position]
        vec = extract_embedding(feature_extractor, image_tensor, device, normalize=True)

        path, class_idx = samples[index_map[position]]
        class_name = classes[class_idx] if classes is not None else str(class_idx)

        embeddings.append(vec)
        metadatas.append({"class": class_name, "image_path": str(path)})
        ids.append(f"img_{position}")

    return np.vstack(embeddings), metadatas, ids


def cosine_similarity(vec_a, vec_b):
    a = np.asarray(vec_a, dtype=np.float32).ravel()
    b = np.asarray(vec_b, dtype=np.float32).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _resolve_dataset(dataset):
    if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
        base = dataset.dataset
        index_map = list(dataset.indices)
    else:
        base = dataset
        index_map = list(range(len(dataset)))

    samples = getattr(base, "samples", None)
    classes = getattr(base, "classes", None)
    if samples is None:
        raise ValueError(
            "Dataset has no `.samples`; expected a torchvision ImageFolder "
            "(or a Subset of one) so we can recover image paths and classes."
        )
    return base, index_map, samples, classes

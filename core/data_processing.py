import os
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from torchvision import datasets, transforms
from collections import Counter

from torchvision.io import read_image
from torchvision.transforms.functional import get_image_size
from PIL import ImageFile

from core import config


ImageFile.LOAD_TRUNCATED_IMAGES = True


def get_class_names():
    sorted_list = sorted([p.name for p in config.RAW_DATA_DIR.iterdir() if p.is_dir()])
    return sorted_list


def explore_dataset():
    import random
    folder_list = get_class_names()
    class_counts = {}
    image_sizes = {}
    sample_k = 5
    for class_folder in folder_list:
        files = os.listdir(os.path.join(config.RAW_DATA_DIR, class_folder))
        Number_of_images = len(files)
        class_counts[class_folder] = Number_of_images
        samples = random.sample(files, min(sample_k, Number_of_images))
        sizes = set()
        for sample in samples:
            img = read_image(os.path.join(config.RAW_DATA_DIR, class_folder, sample))
            img_size = get_image_size(img)
            sizes.add(tuple(img_size))
        image_sizes[class_folder] = sizes

    return {"counts": class_counts, "sizes": image_sizes}


def plot_class_distribution(counts, save_path=None):
    import matplotlib.pyplot as plt

    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    classes = [k for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(classes, values, color="steelblue")
    ax.bar_label(bars, padding=3)

    ax.set_title("Image count per class")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of images")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)

    return fig, ax


def build_transforms(train=True):
    if train:
        transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.RandomRotation(20),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])
    return transform


def get_datasets():
    full_train = datasets.ImageFolder(config.RAW_DATA_DIR, build_transforms(train=True))
    full_eval = datasets.ImageFolder(config.RAW_DATA_DIR, build_transforms(train=False))
    data_size = len(full_train)

    train_len = int(config.TRAIN_RATIO * data_size)
    val_len = int(config.VAL_RATIO * data_size)
    test_len = data_size - train_len - val_len

    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    train_split, val_split, test_split = random_split(
        full_train, [train_len, val_len, test_len], generator=generator
    )

    val_split.dataset = full_eval
    test_split.dataset = full_eval

    return train_split, val_split, test_split


def compute_class_weights(train_dataset):
    classes = [train_dataset.dataset.samples[idx][1]
               for idx in train_dataset.indices]

    counts = Counter(classes)

    num_classes = config.NUM_CLASSES
    total_samples = len(classes)

    weights = torch.tensor(
        [total_samples / (num_classes * counts[c]) for c in range(num_classes)],
        dtype=torch.float,
    )
    return weights


def make_dataloaders(train_dataset, val_dataset, test_dataset, use_weighted_sampler=False):
    if use_weighted_sampler:
        class_weights = compute_class_weights(train_dataset)
        labels = torch.tensor(
            [train_dataset.dataset.samples[idx][1] for idx in train_dataset.indices]
        )
        sample_weights = class_weights[labels]
        sampler = WeightedRandomSampler(
            sample_weights, num_samples=len(sample_weights), replacement=True
        )
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)

    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader

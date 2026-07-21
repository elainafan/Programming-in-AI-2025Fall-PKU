import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import random
import os


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_cifar10_loaders(
    batch_size=64, num_workers=4, validation_split=0.1, data_ratio=1.0
):
    # Data Augmentation for Training
    transform_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    # No Augmentation for Test/Val
    transform_test = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )

    trainset_full = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    # Split Train/Val
    num_train = len(trainset_full)
    indices = list(range(num_train))

    # Reduce dataset if data_ratio < 1.0
    if data_ratio < 1.0:
        keep_num = int(num_train * data_ratio)
        np.random.shuffle(indices)  # Shuffle before cutting to keep random subset
        indices = indices[:keep_num]
        num_train = len(indices)

    split = int(np.floor(validation_split * num_train))
    # We already shuffled if data_ratio < 1.0, but if not, we need to shuffle.
    # Or just shuffle always.
    np.random.shuffle(indices)

    train_idx, val_idx = indices[split:], indices[:split]

    # Use Subset (Note: val set uses transform_train efficiently usually, but strictly should use transform_test.
    # To use different transform, we need dataset copy. For simplicity, we use the test transform for validation by defining a new dataset)
    trainset_clean = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_test
    )

    train_subset = Subset(trainset_full, train_idx)
    val_subset = Subset(trainset_clean, val_idx)

    trainloader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    valloader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    testloader = DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return trainloader, valloader, testloader


def get_tinyimagenet_loaders(
    root="./data/tiny-imagenet-200", batch_size=64, num_workers=4, resize=True
):
    # TinyImageNet mean/std
    # Mean: [0.4802, 0.4481, 0.3975]
    # Std: [0.2302, 0.2265, 0.2262]

    mean = (0.4802, 0.4481, 0.3975)
    std = (0.2302, 0.2265, 0.2262)

    if resize:
        # Resize to 32x32 for compatibility with CIFAR models
        # Stronger augmentation to prevent overfitting
        train_transform = transforms.Compose(
            [
                transforms.Resize(40),  # Resize slightly larger
                transforms.RandomCrop(32),  # Random crop back to 32
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2
                ),  # Add Color Jitter
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        test_transform = transforms.Compose(
            [
                transforms.Resize(32),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        # Keep 64x64
        # Add Padding + RandomCrop and ColorJitter for better generalization
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(64, padding=8),  # Random crop with padding
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        test_transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean, std)]
        )

    data_dir = os.path.join(root)
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(
            f"TinyImageNet train directory not found at {train_dir}"
        )

    trainset = torchvision.datasets.ImageFolder(
        root=train_dir, transform=train_transform
    )
    valset = torchvision.datasets.ImageFolder(root=val_dir, transform=test_transform)

    # TinyImageNet test set does not have labels available easily, we usually use Val as Test

    trainloader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    valloader = DataLoader(
        valset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return trainloader, valloader, valloader  # Return valloader as testloader


def one_hot(labels, num_classes=10):
    # labels: [N] numpy array
    N = labels.shape[0]
    res = np.zeros((N, num_classes), dtype=np.float32)
    res[np.arange(N), labels] = 1.0
    return res

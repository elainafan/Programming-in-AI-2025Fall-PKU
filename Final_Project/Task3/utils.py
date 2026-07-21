import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import random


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


def one_hot(labels, num_classes=10):
    # labels: [N] numpy array
    N = labels.shape[0]
    res = np.zeros((N, num_classes), dtype=np.float32)
    res[np.arange(N), labels] = 1.0
    return res

import numpy as np
import torch
from torchvision import datasets
import torchvision.transforms.v2 as v2
import mytensor
from mytensor import nn
from mytensor import Tensor

transform = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5], std=[0.5]),
    ]
)

mnist_train = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
mnist_test = datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

train_images = np.array([img for img, label in mnist_train])
train_labels = np.array([label for img, label in mnist_train])

train_images_tensor = Tensor.from_numpy(train_images)

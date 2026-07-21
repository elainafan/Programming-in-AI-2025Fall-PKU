import torch
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str = "") -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_loss_curve(loss_history, path):
    try:
        plt.figure(figsize=(10, 5))
        plt.plot(
            range(1, len(loss_history) + 1),
            loss_history,
            marker="o",
            label="Train Loss",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss Curve")
        plt.grid(True)
        plt.legend()
        plt.savefig(path)
        plt.close()
    except Exception as e:
        print(f"Plotting failed: {e}")


def evaluate_model(model, dataloader, device, criterion=None):
    """通用评估函数：计算准确率和Loss"""
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if criterion:
                loss = criterion(outputs, labels)
                running_loss += loss.item()

    acc = 100 * correct / total
    avg_loss = running_loss / len(dataloader) if criterion else 0.0
    return acc, avg_loss

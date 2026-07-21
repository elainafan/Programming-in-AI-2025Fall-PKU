import os
import argparse
import time
import gc
import json
import numpy as np
import matplotlib.pyplot as plt

from mytorch.task1_operators import Tensor

try:
    import mytensor

    GPU_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Failed to import mytensor: {e}")
    GPU_AVAILABLE = False

from mytorch.task1_optimizer import SGD, Adam
from mytorch.task2_autodiff import compute_gradient_of_variables
from mytorch.task1_operators import cross_entropy
from utils import (
    get_cifar10_loaders,
    get_tinyimagenet_loaders,
    seed_everything,
    one_hot,
)
from models import get_model  # task3 specific models.py


def parse_args():
    parser = argparse.ArgumentParser(description="Mytorch CIFAR-10 Training")
    parser.add_argument(
        "--dataset", type=str, default="cifar10", choices=["cifar10", "tinyimagenet"]
    )
    parser.add_argument(
        "--model", type=str, default="lenet", choices=["lenet", "minivgg", "minivgg64"]
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--cuda", action="store_true", help="Use C++ CUDA Backend")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"])
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for SGD")
    parser.add_argument(
        "--weight-decay", type=float, default=5e-4, help="Weight decay (L2 penalty)"
    )
    parser.add_argument(
        "--debug-steps",
        type=int,
        default=-1,
        help="Limit batches per epoch for debugging",
    )
    parser.add_argument(
        "--data-ratio",
        type=float,
        default=1.0,
        help="Ratio of training data to use (0.0-1.0)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Directory to save logs and plots",
    )
    return parser.parse_args()


def to_device(param_list, device="cuda"):
    if device == "cuda" and GPU_AVAILABLE:
        # print("Moving model inputs/params to GPU...")
        for p in param_list:
            if isinstance(p.cached_data, np.ndarray):
                # Convert numpy -> GPU Tensor
                p.cached_data = mytensor.Tensor.from_numpy(p.cached_data)
            # If already mytensor, ensure it is on GPU? from_numpy is GPU by default in tensornn.cu
    elif device == "cpu":
        for p in param_list:
            if hasattr(p.cached_data, "numpy"):  # is mytensor
                p.cached_data = p.cached_data.numpy()


def evaluate_model(model, loader, device="cuda"):
    model.eval()
    correct = 0
    total = 0

    for i, (inputs, labels) in enumerate(loader):
        inputs_np = inputs.numpy()
        labels_np = labels.numpy()

        if device == "cuda" and GPU_AVAILABLE:
            data = Tensor(mytensor.Tensor.from_numpy(inputs_np), requires_grad=False)
        else:
            data = Tensor(inputs_np, requires_grad=False)

        logits = model(data)

        if isinstance(logits.cached_data, np.ndarray):
            pred = np.argmax(logits.cached_data, axis=1)
        else:
            # mytensor -> numpy
            pred = np.argmax(logits.cached_data.numpy(), axis=1)

        correct += (pred == labels_np).sum()
        total += labels_np.shape[0]

    return float(correct) / total * 100.0


def main():
    args = parse_args()
    seed_everything(42)

    device = "cuda" if args.cuda and GPU_AVAILABLE else "cpu"

    print(f"--- Configuration ---")
    print(f"Model: {args.model.upper()} | Device: {device.upper()}")
    print(
        f"Optim: {args.optimizer.upper()} | LR: {args.lr} | Batch: {args.batch_size} | Mom: {args.momentum} | WD: {args.weight_decay}"
    )

    num_classes = 10
    if args.dataset == "cifar10":
        trainloader, valloader, testloader = get_cifar10_loaders(
            batch_size=args.batch_size, data_ratio=args.data_ratio
        )
    elif args.dataset == "tinyimagenet":
        resize = True
        img_size_str = "32x32"
        if args.model == "minivgg64":
            resize = False
            img_size_str = "64x64"

        print(f"Loading TinyImageNet (Resized to {img_size_str})...")
        trainloader, valloader, testloader = get_tinyimagenet_loaders(
            batch_size=args.batch_size, resize=resize
        )
        num_classes = 200

    model = get_model(args.model, num_classes=num_classes)

    print("Moving model to device...")
    to_device(model.parameters(), device)

    if args.optimizer == "sgd":
        optimizer = SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "adam":
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("\n--- Start Training ---")
    start_time = time.time()

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_acc": []}

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    for epoch in range(args.epochs):
        if epoch == 20 or epoch == 40:
            optimizer.lr *= 0.1
            print(f"--- Learning Rate decayed to {optimizer.lr} ---")

        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0

        num_batches = len(trainloader)

        for batch_idx, (inputs, labels) in enumerate(trainloader):
            inputs_np = inputs.numpy()
            labels_np = labels.numpy()

            if device == "cuda":
                x = Tensor(mytensor.Tensor.from_numpy(inputs_np), requires_grad=False)
                y = Tensor(
                    mytensor.Tensor.from_numpy(labels_np.astype(np.float32)),
                    requires_grad=False,
                )
            else:
                x = Tensor(inputs_np, requires_grad=False)
                # CPU fallback implementation expects One-Hot
                y_one_hot = one_hot(labels_np, num_classes=num_classes)
                y = Tensor(y_one_hot, requires_grad=False)

            logits = model(x)
            loss = get_model_loss(logits, y, device)

            optimizer.zero_grad()

            if device == "cuda":
                grad_seed = mytensor.Tensor.from_numpy(
                    np.array([1.0], dtype=np.float32)
                )
            else:
                grad_seed = np.array([1.0], dtype=np.float32)

            compute_gradient_of_variables(loss, Tensor(grad_seed))

            optimizer.step()

            if GPU_AVAILABLE and hasattr(loss.cached_data, "numpy"):  # mytensor
                l = loss.cached_data.numpy()[0]
                pred = np.argmax(logits.cached_data.numpy(), axis=1)
            else:
                l = loss.cached_data
                if isinstance(l, np.ndarray):
                    l = l.reshape(-1)[0]
                pred = np.argmax(logits.cached_data, axis=1)

            epoch_loss += l
            correct += (pred == labels_np).sum()
            total += labels_np.shape[0]

            del x, y, logits, loss, grad_seed
            # gc.collect()

            if args.debug_steps > 0 and batch_idx >= args.debug_steps:
                print(f"DEBUG: Breaking early at batch {batch_idx}")
                break
            if batch_idx % 10 == 0:
                print(
                    f"Epoch {epoch+1} | Batch {batch_idx}/{num_batches} | Loss {l:.4f} | Acc {correct/total:.4f}"
                )

        avg_loss = epoch_loss / num_batches
        train_acc = float(correct) / total * 100.0

        val_acc = evaluate_model(model, valloader, device)

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(float(avg_loss))
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%"
        )

    total_time = time.time() - start_time
    print(f"\nTraining Finished. Total Time: {total_time:.1f}s")

    with open(os.path.join(args.output_dir, "training_log.json"), "w") as f:
        json.dump(history, f, indent=4)
        print(
            f"Training log saved to {os.path.join(args.output_dir, 'training_log.json')}"
        )

    plt.figure(figsize=(10, 5))
    plt.plot(history["epoch"], history["train_loss"], label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, "loss_curve.png"))
    print(f"Loss curve saved to {os.path.join(args.output_dir, 'loss_curve.png')}")

    plt.figure(figsize=(10, 5))
    plt.plot(history["epoch"], history["train_acc"], label="Train Acc")
    plt.plot(history["epoch"], history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, "acc_curve.png"))
    print(f"Accuracy curve saved to {os.path.join(args.output_dir, 'acc_curve.png')}")

    print("\n--- Final Test on Test Set ---")
    test_acc = evaluate_model(model, testloader, device)
    print(f"Final Test Accuracy: {test_acc:.2f}%")


def get_model_loss(logits, target, device):

    return cross_entropy(logits, target)


if __name__ == "__main__":
    main()

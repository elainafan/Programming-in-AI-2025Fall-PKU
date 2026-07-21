import argparse
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os

# 引入自定义模块 (保持 models.py 和 utils.py 不变)
from models import get_model
from utils import seed_everything, get_device, plot_loss_curve, evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 Training Task")

    # --- 模型与硬件参数 ---
    parser.add_argument(
        "--model",
        type=str,
        default="lenet",
        choices=["lenet", "minivgg"],
        help="Choose model: 'lenet' or 'minivgg'",
    )
    parser.add_argument(
        "--device", type=str, default="", help="Manual device selection (e.g., cuda:0)"
    )
    parser.add_argument(
        "--num-workers", type=int, default=8, help="Data loading workers"
    )
    parser.add_argument(
        "--amp", action="store_true", help="Enable Mixed Precision (AMP)"
    )
    parser.add_argument("--output-dir", type=str, default="./output")

    # --- 训练超参数 ---
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)

    # --- 优化器参数 (新增) ---
    parser.add_argument(
        "--optimizer",
        type=str,
        default="sgd",
        choices=["sgd", "adam"],
        help="Optimizer type: 'sgd' or 'adam'",
    )
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument(
        "--momentum", type=float, default=0.9, help="Momentum (for SGD only)"
    )
    parser.add_argument(
        "--weight-decay", type=float, default=5e-4, help="Weight decay (L2 penalty)"
    )

    return parser.parse_args()


def main():
    # 1. 环境初始化
    args = parse_args()
    seed_everything(42)
    device = get_device(args.device)

    # 解决 OpenMP 报错
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"--- Configuration ---")
    print(f"Model: {args.model.upper()} | Device: {device} | AMP: {args.amp}")
    print(f"Optim: {args.optimizer.upper()} | LR: {args.lr} | WD: {args.weight_decay}")
    if args.optimizer == "sgd":
        print(f"Momentum: {args.momentum}")

    # --- 2. 数据准备 (保持之前的逻辑：增强训练 + 干净评估) ---

    # 训练用：带增强
    transform_train_aug = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    # 评估用：无增强
    transform_test = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )

    full_dataset_aug = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train_aug
    )
    full_dataset_clean = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_test
    )
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    # 手动划分索引
    num_train = len(full_dataset_aug)
    indices = list(range(num_train))
    split = int(np.floor(0.1 * num_train))  # 10% 验证集
    np.random.shuffle(indices)
    train_idx, val_idx = indices[split:], indices[:split]

    # 创建 Subset
    train_subset_aug = Subset(full_dataset_aug, train_idx)
    train_subset_clean = Subset(full_dataset_clean, train_idx)
    val_subset = Subset(full_dataset_clean, val_idx)

    # 创建 DataLoader
    trainloader_aug = DataLoader(
        train_subset_aug,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    trainloader_clean = DataLoader(
        train_subset_clean,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
    )
    valloader = DataLoader(
        val_subset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
    )
    testloader = DataLoader(
        testset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
    )

    print(f"Data Loaded: Train={len(train_idx)}, Val={len(val_idx)}")

    # --- 3. 模型与优化器配置 (修改重点) ---
    model = get_model(args.model).to(device)

    # [Task 2] Data Parallelism Check
    if torch.cuda.device_count() > 1:
        print(f"Let's use {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)

    criterion = nn.CrossEntropyLoss()

    # 根据参数选择优化器
    if args.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "adam":
        # Adam 不需要 momentum 参数 (它内部使用 betas=(0.9, 0.999))
        optimizer = optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    # 学习率调度器 (通用)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # AMP
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    writer = SummaryWriter(log_dir=str(output_dir / "logs"))
    best_acc = 0.0
    loss_history = []

    print("\n--- Start Training ---")
    start_time = time.time()

    for epoch in range(args.epochs):
        # === 阶段 1: 训练 ===
        model.train()
        running_loss = 0.0

        for inputs, labels in trainloader_aug:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.autocast(
                device_type=device.type, enabled=(args.amp and device.type == "cuda")
            ):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        avg_loss = running_loss / len(trainloader_aug)
        loss_history.append(avg_loss)
        scheduler.step()

        # === 阶段 2: 评估 ===
        train_acc, _ = evaluate_model(model, trainloader_clean, device)
        val_acc, _ = evaluate_model(model, valloader, device)

        writer.add_scalar("Train/Loss", avg_loss, epoch)
        writer.add_scalar("Train/Accuracy_Clean", train_acc, epoch)
        writer.add_scalar("Val/Accuracy", val_acc, epoch)

        print(
            f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} | Train Acc (Clean): {train_acc:.2f}% | Val Acc: {val_acc:.2f}%"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            # Save the original model state_dict (unwrap if parallel)
            state_dict = (
                model.module.state_dict()
                if isinstance(model, nn.DataParallel)
                else model.state_dict()
            )
            torch.save(state_dict, output_dir / "best_model.pth")

    total_time = time.time() - start_time
    print(f"\nTraining Finished. Total Time: {total_time:.2f}s")
    print(f"Best Validation Accuracy: {best_acc:.2f}%")

    plot_loss_curve(loss_history, output_dir / "loss_curve.png")

    # --- 最终测试 ---
    print("\n--- Final Test on Test Set ---")

    # Load best model weights
    # If the model is wrapped in DataParallel, we load into model.module
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(torch.load(output_dir / "best_model.pth"))
    else:
        model.load_state_dict(torch.load(output_dir / "best_model.pth"))

    test_acc, _ = evaluate_model(model, testloader, device)
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    writer.close()


if __name__ == "__main__":
    main()

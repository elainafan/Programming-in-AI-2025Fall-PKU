import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )
    trainloader = DataLoader(trainset, batch_size=32, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=32, shuffle=False, num_workers=2)

    model = LeNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    writer = SummaryWriter(log_dir="runs/lenet_cifar10_task1")

    num_epochs = 10
    print("Start Training...")
    total_start = time.time()

    for epoch in range(num_epochs):
        epoch_start = time.time()
        running_loss = 0.0

        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(trainloader)
        epoch_duration = time.time() - epoch_start
        writer.add_scalar("train/epoch_loss", avg_loss, epoch + 1)
        print(
            f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}, "
            f"Time: {epoch_duration:.2f}s"
        )

    print(f"Finished Training. Total Time: {time.time() - total_start:.2f}s")

    torch.save(model.state_dict(), "./task1_lenet_cifar10.pth")
    print("Model saved to ./task1_lenet_cifar10.pth")

    classes = (
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    )
    model.eval()
    correct = 0
    total = 0
    per_class_correct = torch.zeros(10, dtype=torch.long, device=device)
    per_class_total = torch.zeros(10, dtype=torch.long, device=device)

    with torch.inference_mode():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            predicted = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for class_index in range(len(classes)):
                mask = labels == class_index
                per_class_correct[class_index] += (predicted[mask] == class_index).sum()
                per_class_total[class_index] += mask.sum()

    print(
        "Accuracy of the model on the 10000 test images: "
        f"{100 * correct / total:.2f}%"
    )

    per_class_acc = per_class_correct.float() / per_class_total.clamp_min(1).float()
    for class_name, accuracy in zip(classes, per_class_acc.tolist()):
        print(f"{class_name:>10s}: {accuracy * 100:5.2f}%")

    writer.close()


if __name__ == "__main__":
    main()

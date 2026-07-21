import numpy as np

from mytorch.task1_operators import (
    Tensor,
    cross_entropy,
    conv2d,
    flatten,
    linear,
    max_pool2d,
    relu,
)


class Module:

    def parameters(self):
        return []

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class LeNet(Module):

    def __init__(self, num_classes=10):
        self.training = True

        # LeNet Architecture:
        # Conv1: 3 -> 6, kernel 5x5
        # Pool1: 2x2
        # Conv2: 6 -> 16, kernel 5x5
        # Pool2: 2x2
        # Flatten
        # FC1: 16*5*5 -> 120
        # FC2: 120 -> 84
        # FC3: 84 -> 10

        # Xavier/Kaiming Intialization style

        # Conv1
        self.c1_w = Tensor(
            np.random.randn(6, 3, 5, 5).astype(np.float32) * np.sqrt(2.0 / (3 * 5 * 5)),
            requires_grad=True,
        )
        self.c1_b = Tensor(np.zeros(6, dtype=np.float32), requires_grad=True)

        # Conv2
        self.c2_w = Tensor(
            np.random.randn(16, 6, 5, 5).astype(np.float32)
            * np.sqrt(2.0 / (6 * 5 * 5)),
            requires_grad=True,
        )
        self.c2_b = Tensor(np.zeros(16, dtype=np.float32), requires_grad=True)

        # FC1: 16*5*5 = 400 -> 120
        self.fc1_w = Tensor(
            np.random.randn(120, 400).astype(np.float32) * np.sqrt(2.0 / 400),
            requires_grad=True,
        )
        self.fc1_b = Tensor(np.zeros(120, dtype=np.float32), requires_grad=True)

        # FC2: 120 -> 84
        self.fc2_w = Tensor(
            np.random.randn(84, 120).astype(np.float32) * np.sqrt(2.0 / 120),
            requires_grad=True,
        )
        self.fc2_b = Tensor(np.zeros(84, dtype=np.float32), requires_grad=True)

        # FC3: 84 -> 10
        self.fc3_w = Tensor(
            np.random.randn(num_classes, 84).astype(np.float32) * np.sqrt(2.0 / 84),
            requires_grad=True,
        )
        self.fc3_b = Tensor(np.zeros(num_classes, dtype=np.float32), requires_grad=True)

    def forward(self, x):
        # x shape: [N, 3, 32, 32]

        # Block 1
        x = conv2d(x, self.c1_w, self.c1_b, stride=1, padding=0)  # 28x28
        x = relu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)  # 14x14

        # Block 2
        x = conv2d(x, self.c2_w, self.c2_b, stride=1, padding=0)  # 10x10
        x = relu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)  # 5x5

        # Flatten
        x = flatten(x)  # N x 400

        # FC1
        x = linear(x, self.fc1_w, self.fc1_b)
        x = relu(x)

        # FC2
        x = linear(x, self.fc2_w, self.fc2_b)
        x = relu(x)

        # FC3
        x = linear(x, self.fc3_w, self.fc3_b)

        return x

    def parameters(self):
        return [
            self.c1_w,
            self.c1_b,
            self.c2_w,
            self.c2_b,
            self.fc1_w,
            self.fc1_b,
            self.fc2_w,
            self.fc2_b,
            self.fc3_w,
            self.fc3_b,
        ]


class MiniVGG(Module):

    def __init__(self, num_classes=10):
        self.training = True

        # Block 1
        # Conv 3->64 (3x3 pad 1)
        self.b1_c1_w = Tensor(
            np.random.randn(64, 3, 3, 3).astype(np.float32)
            * np.sqrt(2.0 / (3 * 3 * 3)),
            requires_grad=True,
        )
        self.b1_c1_b = Tensor(np.zeros(64, dtype=np.float32), requires_grad=True)

        # Conv 64->64 (3x3 pad 1)
        self.b1_c2_w = Tensor(
            np.random.randn(64, 64, 3, 3).astype(np.float32)
            * np.sqrt(2.0 / (64 * 3 * 3)),
            requires_grad=True,
        )
        self.b1_c2_b = Tensor(np.zeros(64, dtype=np.float32), requires_grad=True)

        # Block 2
        # Conv 64->128 (3x3 pad 1)
        self.b2_c1_w = Tensor(
            np.random.randn(128, 64, 3, 3).astype(np.float32)
            * np.sqrt(2.0 / (64 * 3 * 3)),
            requires_grad=True,
        )
        self.b2_c1_b = Tensor(np.zeros(128, dtype=np.float32), requires_grad=True)

        # Conv 128->128 (3x3 pad 1)
        self.b2_c2_w = Tensor(
            np.random.randn(128, 128, 3, 3).astype(np.float32)
            * np.sqrt(2.0 / (128 * 3 * 3)),
            requires_grad=True,
        )
        self.b2_c2_b = Tensor(np.zeros(128, dtype=np.float32), requires_grad=True)

        # Block 3
        # Conv 128->256 (3x3 pad 1)
        self.b3_c1_w = Tensor(
            np.random.randn(256, 128, 3, 3).astype(np.float32)
            * np.sqrt(2.0 / (128 * 3 * 3)),
            requires_grad=True,
        )
        self.b3_c1_b = Tensor(np.zeros(256, dtype=np.float32), requires_grad=True)

        # Conv 256->256 (3x3 pad 1)
        self.b3_c2_w = Tensor(
            np.random.randn(256, 256, 3, 3).astype(np.float32)
            * np.sqrt(2.0 / (256 * 3 * 3)),
            requires_grad=True,
        )
        self.b3_c2_b = Tensor(np.zeros(256, dtype=np.float32), requires_grad=True)

        # Classifier
        # Linear 256 -> 10
        self.fc_w = Tensor(
            np.random.randn(num_classes, 256).astype(np.float32) * np.sqrt(2.0 / 256),
            requires_grad=True,
        )
        self.fc_b = Tensor(np.zeros(num_classes, dtype=np.float32), requires_grad=True)

    def forward(self, x):
        # x: 3x32x32

        # Block 1
        x = conv2d(x, self.b1_c1_w, self.b1_c1_b, stride=1, padding=1)
        x = relu(x)
        x = conv2d(x, self.b1_c2_w, self.b1_c2_b, stride=1, padding=1)
        x = relu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)  # -> 16x16

        # Block 2
        x = conv2d(x, self.b2_c1_w, self.b2_c1_b, stride=1, padding=1)
        x = relu(x)
        x = conv2d(x, self.b2_c2_w, self.b2_c2_b, stride=1, padding=1)
        x = relu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)  # -> 8x8

        # Block 3
        x = conv2d(x, self.b3_c1_w, self.b3_c1_b, stride=1, padding=1)
        x = relu(x)
        x = conv2d(x, self.b3_c2_w, self.b3_c2_b, stride=1, padding=1)
        x = relu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)  # -> 4x4

        # Global Pool Simulation using MaxPool (4x4 -> 1x1)
        x = max_pool2d(x, kernel_size=4, stride=4)  # -> 1x1

        # Flatten
        x = flatten(x)  # N x 256

        # --- Manual Dropout (p=0.5) ---
        # Only active during training
        if self.training:
            # PyTorch style Inverted Dropout: Mask * (1/(1-p))
            # Generate mask on CPU then move to GPU (limitation of current mytensor)
            try:
                import mytensor

                # Check if x is on GPU
                is_gpu = x.cached_data.getDevice() == mytensor.TensorDevice.GPU
            except:
                is_gpu = False  # Fallback

            if is_gpu:
                # Generate random mask on CPU
                batch_size, dim = x.shape
                # Keep prob = 0.5
                p = 0.5
                scale = 1.0 / (1 - p)
                mask_np = (np.random.rand(batch_size, dim) > p).astype(
                    np.float32
                ) * scale
                # To GPU
                mask = Tensor(mytensor.Tensor.from_numpy(mask_np), requires_grad=False)
                x = x * mask
            else:
                # CPU Numpy case
                batch_size, dim = x.shape
                p = 0.5
                scale = 1.0 / (1 - p)
                mask = (np.random.rand(batch_size, dim) > p).astype(np.float32) * scale
                x = x * mask
        # ------------------------------

        # Classifier
        x = linear(x, self.fc_w, self.fc_b)

        return x

    def parameters(self):
        return [
            self.b1_c1_w,
            self.b1_c1_b,
            self.b1_c2_w,
            self.b1_c2_b,
            self.b2_c1_w,
            self.b2_c1_b,
            self.b2_c2_w,
            self.b2_c2_b,
            self.b3_c1_w,
            self.b3_c1_b,
            self.b3_c2_w,
            self.b3_c2_b,
            self.fc_w,
            self.fc_b,
        ]


class MiniVGG64(MiniVGG):
    """
    MiniVGG adapted for 64x64 input (TinyImageNet native resolution).
    """

    def __init__(self, num_classes=10):
        super().__init__(num_classes=num_classes)
        # Re-initialize FC layer because input dimension changed
        # Old: 256 -> num_classes
        # New: 256 * 4 * 4 = 4096 -> num_classes
        self.fc_w = Tensor(
            np.random.randn(num_classes, 4096).astype(np.float32) * np.sqrt(2.0 / 4096),
            requires_grad=True,
        )
        self.fc_b = Tensor(np.zeros(num_classes, dtype=np.float32), requires_grad=True)

    def forward(self, x):
        # x: 3x64x64

        # Block 1
        x = conv2d(x, self.b1_c1_w, self.b1_c1_b, stride=1, padding=1)
        x = relu(x)
        x = conv2d(x, self.b1_c2_w, self.b1_c2_b, stride=1, padding=1)
        x = relu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)  # -> 32x32

        # Block 2
        x = conv2d(x, self.b2_c1_w, self.b2_c1_b, stride=1, padding=1)
        x = relu(x)
        x = conv2d(x, self.b2_c2_w, self.b2_c2_b, stride=1, padding=1)
        x = relu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)  # -> 16x16

        # Block 3
        x = conv2d(x, self.b3_c1_w, self.b3_c1_b, stride=1, padding=1)
        x = relu(x)
        x = conv2d(x, self.b3_c2_w, self.b3_c2_b, stride=1, padding=1)
        x = relu(x)
        x = max_pool2d(x, kernel_size=2, stride=2)  # -> 8x8

        x = max_pool2d(x, kernel_size=2, stride=2)  # 8x8 -> 4x4

        # Flatten
        x = flatten(x)  # N x (256 * 4 * 4) = 4096

        # --- Manual Dropout (p=0.5) ---
        if self.training:
            try:
                import mytensor

                is_gpu = x.cached_data.getDevice() == mytensor.TensorDevice.GPU
            except:
                is_gpu = False

            if is_gpu:
                batch_size, dim = x.shape
                p = 0.5
                scale = 1.0 / (1 - p)
                mask_np = (np.random.rand(batch_size, dim) > p).astype(
                    np.float32
                ) * scale
                mask = Tensor(mytensor.Tensor.from_numpy(mask_np), requires_grad=False)
                x = x * mask
            else:
                batch_size, dim = x.shape
                p = 0.5
                scale = 1.0 / (1 - p)
                mask = (np.random.rand(batch_size, dim) > p).astype(np.float32) * scale
                x = x * mask
        # ------------------------------

        # Classifier
        x = linear(x, self.fc_w, self.fc_b)

        return x


def get_model(name, num_classes=10):
    if name == "lenet":
        return LeNet(num_classes=num_classes)
    elif name == "minivgg":
        return MiniVGG(num_classes=num_classes)
    elif name == "minivgg64":
        return MiniVGG64(num_classes=num_classes)
    else:
        raise ValueError(f"Model {name} not supported yet in Task3")

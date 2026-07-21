import torch
import numpy as np
import mytensor
from mytensor import Tensor
from mytensor import nn

from utils import assert_allclose


def test_cross_entropy_forward():
    N, C = 5, 10

    x = np.random.randn(N, C).astype(np.float32)
    label = np.random.randint(0, C, size=(N,))

    tx = torch.tensor(x, requires_grad=True)
    tl = torch.tensor(label, dtype=torch.long)
    tp = torch.softmax(tx, dim=1)
    tp_numpy = tp.detach().numpy()
    torch_loss = -(torch.log(tp[torch.arange(N), tl])).mean().item()

    myx = Tensor.from_numpy(tp_numpy)
    myl = Tensor.from_numpy(label)
    my_loss = nn.cross_entropy_forward(myx, myl)

    assert_allclose(torch_loss, my_loss)
    print("Cross Entropy forward passed!")


def test_cross_entropy_backward():
    N, C = 5, 10
    x = np.random.randn(N, C).astype(np.float32)
    label = np.random.randint(0, C, size=(N,))

    tx = torch.tensor(x, requires_grad=True)
    tl = torch.tensor(label, dtype=torch.long)
    tp = torch.softmax(tx, dim=1)
    tp_numpy = tp.detach().numpy()
    torch_loss = -(torch.log(tp[torch.arange(N), tl])).mean()
    torch_loss.backward()
    torch_grad = tx.grad.detach().numpy()

    myx = Tensor.from_numpy(tp_numpy)
    myl = Tensor.from_numpy(label)
    my_grad_tensor = nn.cross_entropy_backward(myx, myl)
    my_grad = my_grad_tensor.numpy()

    assert_allclose(my_grad, torch_grad)
    print("Cross Entropy backward passed!")


if __name__ == "__main__":
    test_cross_entropy_forward()
    test_cross_entropy_backward()

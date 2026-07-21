import torch
import numpy as np
import mytensor
from mytensor import Tensor

from utils import assert_allclose


def test_relu_forward():

    x = np.random.randn(4, 5).astype(np.float32)

    tx = torch.tensor(x, requires_grad=True)
    ty = torch.relu(tx)
    torch_out = ty.detach().numpy()

    myx = Tensor.from_numpy(x)

    myy = myx.relu_forward()
    my_out = myy.numpy()

    assert_allclose(my_out, torch_out)
    print("ReLU forward passed!")


def test_relu_backward():
    x = np.random.randn(4, 5).astype(np.float32)
    grad = np.random.randn(4, 5).astype(np.float32)

    tx = torch.tensor(x, requires_grad=True)
    ty = torch.relu(tx)
    ty.backward(torch.tensor(grad))
    torch_grad = tx.grad.numpy()

    myx = Tensor.from_numpy(x)
    myy = myx.relu_forward()
    my_grad_tensor = myy.relu_backward(myx, Tensor.from_numpy(grad))
    my_grad = my_grad_tensor.numpy()

    assert_allclose(my_grad, torch_grad)
    print("ReLU backward passed!")


if __name__ == "__main__":
    test_relu_forward()
    test_relu_backward()

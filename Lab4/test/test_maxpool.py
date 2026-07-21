import torch
import numpy as np
import mytensor
from mytensor import Tensor
from mytensor import nn

from utils import assert_allclose


def test_maxpool_forward():
    N, C, H, W = 2, 3, 8, 8
    PH, PW = 2, 2
    stride_h, stride_w = 2, 2

    x = np.random.randn(N, C, H, W).astype(np.float32)

    tx = torch.tensor(x)
    ty = torch.nn.functional.max_pool2d(
        tx, kernel_size=(PH, PW), stride=(stride_h, stride_w)
    )

    torch_out = ty.detach().numpy()

    myx = Tensor.from_numpy(x)
    myy = nn.max_pool_forward(myx, PH, PW, stride_h, stride_w)
    my_out = myy.numpy()

    assert_allclose(my_out, torch_out)
    print("Max pool forward passed!")


def test_max_pool_backward():
    N, C, H, W = 2, 3, 8, 8
    PH, PW = 2, 2
    stride_h, stride_w = 2, 2

    x = np.random.randn(N, C, H, W).astype(np.float32)

    tx = torch.tensor(x, requires_grad=True)
    ty = torch.nn.functional.max_pool2d(
        tx, kernel_size=(PH, PW), stride=(stride_h, stride_w)
    )

    N, C, out_h, out_w = ty.shape
    grad = np.random.randn(N, C, out_h, out_w).astype(np.float32)
    torch_grad = torch.tensor(grad)

    ty.backward(torch_grad)
    torch_grad_x = tx.grad.detach().numpy()

    myx = Tensor.from_numpy(x)
    myy = nn.max_pool_forward(myx, PH, PW, stride_h, stride_w)

    my_grad = Tensor.from_numpy(grad)

    my_grad_x_tensor = nn.max_pool_backward(
        myx, myy, my_grad, PH, PW, stride_h, stride_w
    )

    my_grad_x = my_grad_x_tensor.numpy()

    assert_allclose(my_grad_x, torch_grad_x)

    print("Max pool backward passed!")


if __name__ == "__main__":
    test_maxpool_forward()
    test_max_pool_backward()

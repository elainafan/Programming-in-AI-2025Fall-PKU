import torch
import numpy as np
import mytensor
from mytensor import Tensor
from mytensor import nn

from utils import assert_allclose


def test_full_connect_forward():
    batch_size, input_size, output_size = 4, 8, 3
    x = np.random.randn(batch_size, input_size).astype(np.float32)
    W = np.random.randn(output_size, input_size).astype(np.float32)
    b = np.random.randn(output_size).astype(np.float32)

    tx = torch.tensor(x, requires_grad=True)
    tw = torch.tensor(W, requires_grad=True)
    tb = torch.tensor(b, requires_grad=True)
    ty = torch.nn.functional.linear(tx, tw, tb)
    torch_out = ty.detach().numpy()

    myx = Tensor.from_numpy(x)
    myw = Tensor.from_numpy(W)
    myb = Tensor.from_numpy(b)
    myy = nn.full_connect_forward(myx, myw, myb)
    my_out = myy.numpy()

    assert_allclose(my_out, torch_out)
    print("Full connect forward passed!")


def test_full_connect_backward():
    batch_size, input_size, output_size = 4, 8, 3
    x = np.random.randn(batch_size, input_size).astype(np.float32)
    W = np.random.randn(output_size, input_size).astype(np.float32)
    b = np.random.randn(output_size).astype(np.float32)
    grad = np.random.randn(batch_size, output_size).astype(np.float32)

    tx = torch.tensor(x, requires_grad=True)
    tw = torch.tensor(W, requires_grad=True)
    tb = torch.tensor(b, requires_grad=True)
    ty = torch.nn.functional.linear(tx, tw, tb)
    ty.backward(torch.tensor(grad))
    torch_grad_x = tx.grad.numpy()
    torch_grad_w = tw.grad.numpy()
    torch_grad_b = tb.grad.numpy()

    myx = Tensor.from_numpy(x)
    myw = Tensor.from_numpy(W)
    myb = Tensor.from_numpy(b)
    myy = nn.full_connect_forward(myx, myw, myb)
    my_grad_x_tensor, my_grad_w_tensor, my_grad_b_tensor = nn.full_connect_backward(
        myx, myw, Tensor.from_numpy(grad)
    )
    my_grad_x = my_grad_x_tensor.numpy()
    my_grad_w = my_grad_w_tensor.numpy()
    my_grad_b = my_grad_b_tensor.numpy()

    assert_allclose(torch_grad_x, my_grad_x)
    assert_allclose(torch_grad_w, my_grad_w)
    assert_allclose(torch_grad_b, my_grad_b)

    print("Full connect backward passed!")


if __name__ == "__main__":
    test_full_connect_forward()
    test_full_connect_backward()

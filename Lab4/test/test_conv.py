import torch
import numpy as np
import mytensor
from mytensor import Tensor
from mytensor import nn

from utils import assert_allclose


def test_conv_forward():
    N, C, H, W = 3, 3, 5, 5
    K, KH, KW = 2, 3, 3

    stride_h, stride_w = 2, 2
    pad_h, pad_w = 1, 1

    x = np.random.randn(N, C, H, W).astype(np.float32)
    w = np.random.randn(K, C, KH, KW).astype(np.float32)
    b = np.random.randn(K).astype(np.float32)

    tx = torch.tensor(x, requires_grad=True)
    tw = torch.tensor(w, requires_grad=True)
    tb = torch.tensor(b, requires_grad=True)

    ty = torch.nn.functional.conv2d(
        tx, tw, tb, stride=(stride_h, stride_w), padding=(pad_h, pad_w)
    )

    torch_out = ty.detach().numpy()

    myx = Tensor.from_numpy(x)
    myw = Tensor.from_numpy(w)
    myb = Tensor.from_numpy(b)

    myy = nn.conv_forward(myx, myw, myb, pad_h, pad_w, stride_h, stride_w)

    my_out = myy.numpy()

    assert_allclose(my_out, torch_out)

    print("Conv forward passed!")


def test_conv_backward():
    N, C, H, W = 3, 3, 5, 5
    K, KH, KW = 2, 3, 3

    stride_h, stride_w = 2, 2
    pad_h, pad_w = 1, 1

    x = np.random.randn(N, C, H, W).astype(np.float32)
    w = np.random.randn(K, C, KH, KW).astype(np.float32)
    b = np.random.randn(K).astype(np.float32)

    tx = torch.tensor(x, requires_grad=True)
    tw = torch.tensor(w, requires_grad=True)
    tb = torch.tensor(b, requires_grad=True)

    ty = torch.nn.functional.conv2d(
        tx, tw, tb, stride=(stride_h, stride_w), padding=(pad_h, pad_w)
    )

    N, K, out_h, out_w = ty.shape
    grad = np.random.randn(N, K, out_h, out_w).astype(np.float32)
    torch_grad = torch.tensor(grad, requires_grad=True)

    ty.backward(torch_grad)
    torch_grad_x = tx.grad.detach().numpy()
    torch_grad_w = tw.grad.detach().numpy()
    torch_grad_b = tb.grad.detach().numpy()

    myx = Tensor.from_numpy(x)
    myw = Tensor.from_numpy(w)
    myb = Tensor.from_numpy(b)
    my_grad = Tensor.from_numpy(grad)

    myy = nn.conv_forward(myx, myw, myb, pad_h, pad_w, stride_h, stride_w)

    my_grad_x_tensor, my_grad_w_tensor, my_grad_b_tensor = nn.conv_backward(
        myx, myw, my_grad, pad_h, pad_w, stride_h, stride_w
    )

    my_grad_x = my_grad_x_tensor.numpy()
    my_grad_w = my_grad_w_tensor.numpy()
    my_grad_b = my_grad_b_tensor.numpy()

    assert_allclose(my_grad_x, torch_grad_x)
    assert_allclose(my_grad_w, torch_grad_w)
    assert_allclose(my_grad_b, torch_grad_b)

    print("Conv backward passed!")


if __name__ == "__main__":
    test_conv_forward()
    test_conv_backward()

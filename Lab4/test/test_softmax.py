import torch
import numpy as np
import mytensor
from mytensor import Tensor
from mytensor import nn

from utils import assert_allclose


def test_softmax():
    N, C = 5, 10
    x = np.random.randn(N, C).astype(np.float32)

    tx = torch.tensor(x)
    ty = torch.nn.functional.softmax(tx, dim=1)
    torch_out = ty.detach().numpy()

    myx = Tensor.from_numpy(x)
    myy = nn.softmax_forward(myx)
    my_out = myy.numpy()

    assert_allclose(torch_out, my_out)
    print("Softmax forward passed!")


if __name__ == "__main__":
    test_softmax()

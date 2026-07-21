import torch
import numpy as np


def assert_allclose(a, b, atol=1e-5, rtol=1e-5):
    a = np.asarray(a)
    b = np.asarray(b)
    if not np.allclose(a, b, atol=atol, rtol=rtol):
        diff = np.abs(a - b).max()
        raise AssertionError(f"Max difference {diff} exceeds tolerance")

from pathlib import Path
import sys

import numpy as np

from mytorch._runtime import configure_cuda_dll_search


ROOT = Path(__file__).resolve().parent
for candidate in (ROOT / "build" / "Release", ROOT / "build"):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))

configure_cuda_dll_search()

import mytensor


def test_basic():
    print(f"mytensor module: {mytensor}")

    t1 = mytensor.Tensor.from_numpy(np.ones((2, 3), dtype=np.float32))
    t2 = mytensor.Tensor.from_numpy(np.full((2, 3), 2.0, dtype=np.float32))

    np.testing.assert_allclose(t1.numpy(), 1.0)
    np.testing.assert_allclose(t2.numpy(), 2.0)
    np.testing.assert_allclose((t1 + t2).numpy(), 3.0)
    np.testing.assert_allclose((t1 * t2).numpy(), 2.0)
    print("Basic extension checks passed.")


if __name__ == "__main__":
    test_basic()

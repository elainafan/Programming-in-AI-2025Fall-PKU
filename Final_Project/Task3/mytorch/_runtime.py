import os
from pathlib import Path


_DLL_HANDLES = []
_REGISTERED_DIRECTORIES = set()


def configure_cuda_dll_search():
    """Register CUDA DLL directories for Python 3.8+ on Windows."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    cuda_roots = {
        value
        for name, value in os.environ.items()
        if value and (name == "CUDA_PATH" or name.startswith("CUDA_PATH_V"))
    }
    for root in sorted(cuda_roots):
        bin_dir = Path(root) / "bin"
        resolved = str(bin_dir.resolve())
        if bin_dir.is_dir() and resolved not in _REGISTERED_DIRECTORIES:
            _DLL_HANDLES.append(os.add_dll_directory(resolved))
            _REGISTERED_DIRECTORIES.add(resolved)

import os
from pathlib import Path
import sys


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

LAB_ROOT = Path(__file__).resolve().parents[1]
for candidate in (LAB_ROOT / "build" / "Release", LAB_ROOT / "build"):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))

_DLL_HANDLES = []
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    cuda_roots = {
        value
        for name, value in os.environ.items()
        if value and (name == "CUDA_PATH" or name.startswith("CUDA_PATH_V"))
    }
    for root in sorted(cuda_roots):
        bin_dir = Path(root) / "bin"
        if bin_dir.is_dir():
            _DLL_HANDLES.append(os.add_dll_directory(str(bin_dir.resolve())))

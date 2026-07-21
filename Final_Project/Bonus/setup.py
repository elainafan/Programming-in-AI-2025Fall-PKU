from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os
import platform

# Ensure we are in the right directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Determine OS-specific flags
if platform.system() == "Windows":
    cxx_args = ["/std:c++17"]
else:
    cxx_args = ["-std=c++17"]

setup(
    name="mytensor",
    ext_modules=[
        CUDAExtension(
            "mytensor",
            [
                "src/tensor.cu",
                "src/tensornn.cu",
                "src/tensor_kernel.cu",
            ],
            extra_compile_args={"cxx": cxx_args, "nvcc": ["--extended-lambda", "-O2"]},
            libraries=["cublas"],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)

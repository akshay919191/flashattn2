import os

import torch
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

if not torch.version.cuda:
    raise RuntimeError("Install a CUDA build of PyTorch before building flash-acc-reg.")
if not os.environ.get("TORCH_CUDA_ARCH_LIST") and not torch.cuda.is_available():
    raise RuntimeError("Set TORCH_CUDA_ARCH_LIST when building without a visible GPU.")

debug = os.environ.get("FLASH_DEBUG", "0") == "1"
fast_math = os.environ.get("FLASH_FAST_MATH", "1") == "1"

nvcc_flags = ["-std=c++17", "--expt-relaxed-constexpr", "-lineinfo"]
nvcc_flags += ["-O0", "-G"] if debug else ["-O3"]
if fast_math and not debug:
    nvcc_flags.append("--use_fast_math")


setup(
    name="flash-acc-reg",
    version="0.1.0",
    packages=find_packages(include=["flash_acc_reg*"]),
    ext_modules=[
        CUDAExtension(
            name="flash_acc_reg._C",
            depends=["csrc/" + name + ".cuh" for name in (
                "mma_helpers", "fwd_kernel", "fwd_launch", "bwd_kernel", "bwd_launch"
            )],
            sources=["csrc/bindings.cpp", "csrc/flashattn.cu"],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    python_requires=">=3.10",
)

# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""Stable physical-kernel authoring API."""

from hydroforge.kernels.cuda import (
    CudaCall,
    CudaFill,
    CudaKernel,
    CudaSource,
    CudaWorkspace,
    cuda_functions,
)
from hydroforge.kernels.metal import MetalKernel
from hydroforge.kernels.registry import BackendRegistry
from hydroforge.kernels.slots import SLOTS_HEADER, running_slots, with_slots
from hydroforge.kernels.spec import (
    KernelSpec,
    KernelWorkspace,
    constant,
    literal_value,
    module_enabled,
    module_flag,
    output_requested,
)
from hydroforge.kernels.torch import TorchKernel
from hydroforge.kernels.triton import (
    TritonKernel,
    TritonProgram,
    TritonSequence,
    launch_triton_kernel,
    record_triton_launches,
)

__all__ = [
    "BackendRegistry",
    "CudaCall",
    "CudaFill",
    "CudaKernel",
    "CudaSource",
    "CudaWorkspace",
    "KernelSpec",
    "KernelWorkspace",
    "MetalKernel",
    "SLOTS_HEADER",
    "TorchKernel",
    "TritonKernel",
    "TritonProgram",
    "TritonSequence",
    "constant",
    "cuda_functions",
    "launch_triton_kernel",
    "literal_value",
    "module_enabled",
    "module_flag",
    "output_requested",
    "record_triton_launches",
    "running_slots",
    "with_slots",
]

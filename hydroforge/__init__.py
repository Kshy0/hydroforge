# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""
hydroforge: Generic framework for GPU-accelerated hydrological modelling.

Subpackages, from the lowest layer to the highest
-------------------------------------------------
core        Dependency-free validation, errors, calendars, arrays, and expressions.
contracts   Immutable field, option, schedule, window, and kernel contracts.
platform    Kernel backend facts and selection, environment variables.
parallel    Launcher environment, device selection, process meshes.
io          Atomic files, NetCDF and binary formats, and rank-partitioned output.
kernels     Kernel registration, toolchains, code generation and Torch/Triton/CUDA/
            Metal backends.
mapping     Sparse spatial mapping tables and offline mapping builders.
data        Model inputs, forcing datasets, and input-pipeline utilities.
statistics  Statistics IR, windows, kernel plans, backend programs, and runtime.
declare     Module and model declarations, tensor fields, and their frozen specs
            (a model declares its ``data.InputProxy`` input).
compiler    Pure compilation of a model declaration into its frozen plan.
execution   Model runtime: input binding, materialization, step orchestration,
            structural updates, checkpoints, and backend capture.
model       AbstractModel and the public declarative-model API.
testing     Module construction helpers for tests (same layer as model).
audit       Standalone extractor/validator for HF-UPSTREAM-FIX annotations.
"""

import os
import sys

__all__: list[str] = []

if sys.platform == "darwin":
    # Numba's OpenMP threads bring a second libomp beside PyTorch's, and the two
    # abort the process at the first parallel function. Numba's own workqueue
    # needs no OpenMP; it runs one parallel call at a time.
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
    if "numba" in sys.modules:
        # Functions loaded from Numba's cache do not reread the environment.
        sys.modules["numba"].core.config.reload_config()

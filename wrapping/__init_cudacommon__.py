import contextlib
import sys
import importlib

from cuda.pathfinder import DynamicLibNotFoundError, load_nvidia_dynamic_lib

itk_module = sys.modules["itk"]

# Load the CUDA runtime before the wrapped libraries that need it, from the
# first of:
# 1. a copy already loaded in the process,
# 2. NVIDIA's Python packages (cuda extra), then conda,
# 3. the system search path (LD_LIBRARY_PATH and ldconfig, or PATH),
# 4. CUDA_HOME or CUDA_PATH.
# If it is not found, the system loader searches for it when the wrapped
# libraries are loaded.
with contextlib.suppress(DynamicLibNotFoundError):
    load_nvidia_dynamic_lib("cudart")

# Load the CMake-generated version and assign it to
# `itk.CudaCommon.__version__`.
cudacommon_version = importlib.import_module(
    "itk.cudacommonConfig"
).CUDACOMMON_GLOBAL_VERSION_STRING
cudacommon_module = getattr(itk_module, "CudaCommon")
setattr(cudacommon_module, "__version__", cudacommon_version)

cuda_submodules = ["itk.itkCudaImageFromImage", "itk.itkCudaImageFromCudaArray"]

for mod_name in cuda_submodules:
    mod = importlib.import_module(mod_name)
    for a in dir(mod):
        if a[0] != "_":
            setattr(itk_module, a, getattr(mod, a))


# Expose the global default CUDA device selection functions at the
# top-level `itk` namespace. The imports are deferred until call time
# because the SWIG sub-module is not fully usable during module init.
def set_default_cuda_device(device):
    from itk.itkCudaUtilPython import set_default_cuda_device as _set

    return _set(device)


def get_default_cuda_device():
    from itk.itkCudaUtilPython import get_default_cuda_device as _get

    return _get()


itk_module.set_default_cuda_device = set_default_cuda_device
itk_module.get_default_cuda_device = get_default_cuda_device

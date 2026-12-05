import itk
import warnings


# import importlib
# CudaImagePython = importlib.import_module('itk.itkCudaImagePython')


# Convert an object providing __cuda_array_interface__ to an itkCudaImage.
def _is_c_contiguous(desc) -> bool:
    strides = desc.get("strides")
    if strides is None:
        return True
    expected = np.dtype(desc["typestr"]).itemsize
    for dim_size, stride in zip(reversed(desc["shape"]), reversed(strides)):
        if dim_size > 1 and stride != expected:
            return False
        expected *= dim_size
    return True


def _as_c_contiguous_cuda_array(a):
    if callable(getattr(a, "contiguous", None)):
        # PyTorch tensors
        b = a.contiguous()
    elif callable(getattr(a, "copy", None)):
        # CuPy ndarrays and similar NumPy-like GPU arrays
        try:
            b = a.copy(order="C")
        except TypeError as exc:
            raise ValueError(
                "Input CUDA array is not C-contiguous and could not be copied "
                "into C-contiguous order automatically. Make it C-contiguous first."
            ) from exc
    else:
        raise ValueError(
            "Input CUDA array is not C-contiguous and does not provide "
            "'.contiguous()' or '.copy(order=\"C\")'. Make it C-contiguous first."
        )

    if not _is_c_contiguous(b.__cuda_array_interface__):
        raise ValueError("Failed to convert input CUDA array to a C-contiguous layout.")
    return b


def cuda_image_from_cuda_array(a, is_vector=False, need_contiguous=True):
    """Get an ITK CudaImage view of a CUDA array (PyTorch, CuPy, etc.).

    If is_vector is True, the last axis of the array is treated as the vector
    component dimension (e.g., (Nz, Ny, Nx, C) -> 3D CudaImage of Vector[T, C],
    (Ny, Nx, C) -> 2D CudaImage of Vector[T, C]).

    Non-C-contiguous inputs  are copied into a C-contiguous GPU array
    when supported by the input array type.
    By default, a warning is issued when a copy is performed; set
    need_contiguous=False to suppress it.
    """
    desc = a.__cuda_array_interface__
    if not _is_c_contiguous(desc):
        a = _as_c_contiguous_cuda_array(a)
        desc = a.__cuda_array_interface__
        if need_contiguous:
            warnings.warn(
                "Because the input CUDA array was not C-contiguous, the returned "
                "CudaImage is not a view of the array passed to this function. "
                'Instead, it is a view of the member "base" of the returned image! '
                "If that member is ever garbage collected, this view becomes invalid.",
                stacklevel=2,
            )

    shape = list(desc["shape"])
    ptr = desc["data"][0]
    typestr = desc["typestr"]

    dim = len(shape)
    if is_vector and dim < 2:
        raise ValueError(
            "is_vector=True requires ndim>=2: the last axis is the component "
            f"count and at least one spatial axis must remain; got ndim={dim}."
        )

    nb_comp = 1
    if is_vector:
        nb_comp = shape[-1]
        dim -= 1
        shape = shape[:-1]

    shape.reverse()

    size = itk.Size[dim](shape)

    # Force itk lazy loading to import itk.CudaCommon.get_itk_type
    itk.CudaImage

    pixel_type = getattr(itk, itk.CudaCommon.get_itk_type(typestr))
    if nb_comp > 1:
        pixel_type = itk.Vector[pixel_type, nb_comp]

    gpu_image_type = itk.CudaImage[pixel_type, dim]
    cuda_img = gpu_image_type.New()
    cuda_img.SetRegions(size)

    cuda_img.GetCudaDataManager().SetGPUBufferPointer(ptr)
    cuda_img.GetCudaDataManager().SetCPUDirtyFlag(True)
    cuda_img.GetCudaDataManager().SetGPUDirtyFlag(False)

    # Keep a reference
    cuda_img._SetBase(a)

    return cuda_img

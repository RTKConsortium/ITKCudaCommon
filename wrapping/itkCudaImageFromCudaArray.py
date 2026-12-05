import itk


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


def cuda_image_from_cuda_array(a, is_vector=False, keep_axes=False):
    desc = a.__cuda_array_interface__
    if not _is_c_contiguous(desc):
        raise ValueError(
            "Input CUDA array must be C-contiguous (call .contiguous() first)."
        )

    shape = list(desc["shape"])
    ptr = desc["data"][0]
    typestr = desc["typestr"]

    dim = len(shape)
    nb_comp = 1
    if is_vector or dim > 3:
        nb_comp = shape[-1]
        dim -= 1
        shape = shape[:-1]

    if not keep_axes:
        shape.reverse()

    size = itk.Size[dim](shape)

    # Force itk lazy loading to import itk.CudaCommon.get_itk_type
    itk.CudaImage

    pixel_type = getattr(itk, itk.CudaCommon.get_itk_type(typestr))
    if nb_comp > 1 or is_vector:
        pixel_type = itk.Vector[pixel_type, nb_comp]

    gpu_image_type = itk.CudaImage[pixel_type, dim]
    cuda_img = gpu_image_type.New()
    cuda_img.SetRegions(size)

    cuda_img.GetCudaDataManager().SetGPUBufferPointer(ptr)
    cuda_img.GetCudaDataManager().SetCPUDirtyFlag(True)
    cuda_img.GetCudaDataManager().SetGPUDirtyFlag(False)

    return cuda_img

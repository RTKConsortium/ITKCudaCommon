ITKCudaCommon
=================================

[![GitHub release](https://img.shields.io/github/release/RTKConsortium/ITKCudaCommon.svg)](https://github.com/RTKConsortium/ITKCudaCommon/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/itk-cudacommon-cuda130.svg)](https://pypi.org/project/itk-cudacommon-cuda130)
[![Wheels](https://img.shields.io/pypi/wheel/itk-cudacommon-cuda130.svg)](https://pypi.org/project/itk-cudacommon-cuda130)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/RTKConsortium/ITKCudaCommon/blob/main/LICENSE)
[![][gha-img]][gha-link]

[gha-img]: https://github.com/RTKConsortium/ITKCudaCommon/actions/workflows/build-test-package.yml/badge.svg
[gha-link]: https://github.com/RTKConsortium/ITKCudaCommon/actions/workflows/build-test-package.yml

Overview
--------

[ITKCudaCommon](https://github.com/RTKConsortium/ITKCudaCommon) is an [ITK](https://www.itk.org) module for processing images with Cuda, including the `itk::CudaImage` class and base classes for processing objects of this type, `itk::CudaImageToImageFilter` and `itk::CudaInPlaceImageFilter`. ITKCudaCommon was originally based on the [`GPUCommon` module](https://github.com/InsightSoftwareConsortium/ITK/tree/main/Modules/Core/GPUCommon) for OpenCL.

The installation is described in [`INSTALLATION.md`](./INSTALLATION.md).

CudaCommon's documentation is limited to a few Markdown files ([`README.md`](./README.md), [`cuda_array_interface.md`](./cuda_array_interface.md), [`INSTALLATION.md`](./INSTALLATION.md), etc.) integrated into [RTK's documentation](https://docs.openrtk.org/).

What is a CudaImage?
--------------------

An `itk::CudaImage` is an `itk::Image` (by inheritance) with a new member, `m_DataManager` of type `itk::CudaDataManager`. The role of this member is to manage a GPU memory buffer with the same size as the `itk::Image::m_Buffer`. Data is transferred from one buffer to the other (`m_GPUBuffer` and `m_CPUBuffer`) only when necessary, i.e., when accessing one of the two buffers and the other has been accessed more recently and therefore marked as "dirty" (using the members `m_IsGPUBufferDirty` and `m_IsCPUBufferDirty`).

The Python `CudaImage` wrapping exposes a [`__cuda_array_interface__`](https://numba.readthedocs.io/en/stable/cuda/cuda_array_interface.html) for zero-copy views to other packages such as `PyTorch` or `CuPy`. See the [CUDA array interface documentation](./cuda_array_interface.md) for more information.

Selecting the GPU device
------------------------

When no device is explicitly selected (and no environment variable is set), the GPU used by all freshly created `itk::CudaImage` (or `itk::CudaDataManager`) objects is selected automatically as the device with the maximum FLOPS. In a multi-GPU system you may want to choose a specific device instead.

Call this from C++ **before** creating any `CudaImage`:

```c++
// Use GPU number 2 for all subsequent images.
itk::SetDefaultCudaDevice(2);

// Automatically select the (first) device with the max FLOPS.
itk::SetDefaultCudaDevice(-1);
```

The equivalent is available from Python:

```python
import itk

# Use GPU number 2 for all subsequently created CudaImages.
itk.set_default_cuda_device(2)

# Automatically select the (first) device with the max FLOPS.
itk.set_default_cuda_device(-1)
```

An explicitly set value takes precedence over the `ITK_CUDA_DEFAULT_DEVICE` environment variable which itself takes precedence over the automated value.

Passing a device index outside the valid range throws an `itk::ExceptionObject`. The environment variable must be a non-negative integer, otherwise an exception is thrown.

What is a CudaImageToImageFilter?
---------------------------------

An `itk::CudaImageToImageFilter` and its in place child, `itk::CudaInPlaceImageFilter`, are ITK filters which can be integrated in an ITK pipeline to process an `itk::CudaImage`. They are CUDA equivalent to the CPU classes `itk::ImageToImageFilter` and `itk::InPlaceImageFilter` in [ITK's Common module](https://github.com/InsightSoftwareConsortium/ITK/tree/main/Modules/Core/Common). See the [ITK software guide](https://itk.org/ITKSoftwareGuide/html/) for more information. Their `GPUGenerateData` member function must process the output `CudaImage` objects.

CUDA image operators
--------------------

CudaCommon includes CUDA implementations of common ITK unary and binary image operators.

These operators were added to perform pixel-wise calculations directly on the GPU within an ITK pipeline. They allow pipelines using `itk::CudaImage` to keep image data on the GPU between operations, avoiding transfers to and from CPU memory just to apply these calculations.

CUDA textures
-------------

`itk::CudaTextureManager` copies `float` pixels from a GPU buffer into CUDA texture storage so kernels can sample them at fractional coordinates. Each component of a vector image gets its own texture. A texture handle refers to the stored data and the settings used to read it; it stays the same when an upload refreshes the pixels. A kernel receives the handle of one component, or the handles of all components in a small structure passed by value.

The manager supports 3D volumes and stacks of independent 2D images. Linear filtering blends neighbors along all three axes in a volume, but only within the selected layer of a stack. A CT backprojector can therefore interpolate between detector pixels without mixing projections acquired at different angles. Nearest-neighbor filtering is also available. At the boundary, the texture can extend the edge value or use zero outside the image.

Compatible uploads reuse the GPU allocation and only copy the fresh pixels. A stack of images also keeps its allocation when fewer images are uploaded, such as the shorter last slab of a series of projections. The settings take CUDA's own values: the texture type (`cudaTextureType3D` or `cudaTextureType2DLayered`), the address mode (`cudaAddressModeBorder` or `cudaAddressModeClamp`) and the filter mode (`cudaFilterModeLinear` or `cudaFilterModePoint`). A changed setting, for example `projections->SetTextureType(cudaTextureType2DLayered)` on a manager created with `itk::CudaTextureManager::New()`, takes effect at the next upload, which allocates new textures. Uploads accept a CUDA stream, so that copying the next data into one manager can overlap with kernels sampling another.

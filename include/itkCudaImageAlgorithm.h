/*=========================================================================
 *
 *  Copyright NumFOCUS
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *         https://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/

#ifndef itkCudaImageAlgorithm_h
#define itkCudaImageAlgorithm_h

#include "itkCudaImage.h"
#include "itkCudaUtil.h"
#include "itkIndexRange.h"
#include <cuda_runtime_api.h>
#include <algorithm>

namespace itk
{
/** \class CudaImageAlgorithm
 * \brief GPU counterparts of functions of itk::ImageAlgorithm.
 *
 * \ingroup ITKCudaCommon
 */
struct CudaImageAlgorithm
{
  /** Copy a region of a CUDA image into a region of the same size of another CUDA image on the
   * GPU, like itk::ImageAlgorithm::Copy() does on the CPU for images of the same dimension.
   *
   * The regions must be inside the buffered regions of their images and must not overlap. Each
   * cudaMemcpy3D() copies up to three dimensions of the region, so that a region of up to three
   * dimensions takes a single copy. The copies are enqueued on the default stream of the current
   * device.
   *
   * An input that is up to date only on the CPU, e.g., read from a file, is copied from its CPU
   * buffer: only the region is transferred to the GPU, not the whole input. This transfer blocks
   * the host, and the input stays out of date on the GPU, so each copy transfers the region again.
   */
  template <typename TPixel, unsigned int VImageDimension>
  static void
  Copy(const CudaImage<TPixel, VImageDimension> * inImage,
       CudaImage<TPixel, VImageDimension> *       outImage,
       const ImageRegion<VImageDimension> &       inRegion,
       const ImageRegion<VImageDimension> &       outRegion)
  {
    using RegionType = ImageRegion<VImageDimension>;

    // itk::ImageAlgorithm::Copy() copies regions of different sizes pixel by pixel instead.
    if (inRegion.GetSize() != outRegion.GetSize())
      itkGenericExceptionMacro("Cannot copy a region of size " << inRegion.GetSize() << " into a region of size "
                                                               << outRegion.GetSize());
    if (inRegion.GetNumberOfPixels() == 0)
      return;
    if (!inImage->GetBufferedRegion().IsInside(inRegion) || !outImage->GetBufferedRegion().IsInside(outRegion))
      itkGenericExceptionMacro("The regions of a CUDA copy must be inside the buffered regions");

    // A dirty GPU buffer means that the CPU buffer holds the up-to-date pixels.
    const bool           fromCPU = inImage->GetCudaDataManager()->IsGPUBufferDirty();
    const cudaMemcpyKind kind = fromCPU ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;

    const auto * in = fromCPU ? inImage->GetBufferPointer()
                              : static_cast<const TPixel *>(inImage->GetCudaDataManager()->GetConstGPUBufferPointer());
    auto *       out = static_cast<TPixel *>(outImage->GetCudaDataManager()->GetGPUBufferPointer());

    const RegionType & inBufferedRegion = inImage->GetBufferedRegion();
    const RegionType & outBufferedRegion = outImage->GetBufferedRegion();
    const auto &       size = inRegion.GetSize();

    // Compute the number of continuous pixel which can be copied.
    size_t       numberOfPixel = 1;
    unsigned int movingDirection = 0;
    do
    {
      numberOfPixel *= inRegion.GetSize(movingDirection);
      ++movingDirection;
    }
    // The copy regions must extend to the full buffered region, to
    // ensure continuity of pixels between dimensions.
    while (movingDirection < RegionType::ImageDimension &&
           inRegion.GetSize(movingDirection - 1) == inBufferedRegion.GetSize(movingDirection - 1) &&
           outRegion.GetSize(movingDirection - 1) == outBufferedRegion.GetSize(movingDirection - 1) &&
           inBufferedRegion.GetSize(movingDirection - 1) == outBufferedRegion.GetSize(movingDirection - 1));

    if (movingDirection == VImageDimension)
    {
      CUDA_CHECK(cudaMemcpy(out + outImage->ComputeOffset(outRegion.GetIndex()),
                            in + inImage->ComputeOffset(inRegion.GetIndex()),
                            numberOfPixel * sizeof(TPixel),
                            kind));
      return;
    }

    // Otherwise, each cudaMemcpy3D() copies a 2D array of chunks of numberOfPixel continuous
    // pixels: size[d1] chunks along d1, the first dimension after the continuous ones, times
    // size[d1 + 1] along the next one, or 1 if d1 is the last dimension. CUDA calls a chunk a row.
    const unsigned int d1 = movingDirection;
    const size_t       chunksAlongD1 = size[d1];
    const size_t       chunksAlongD2 = d1 + 1 < VImageDimension ? size[d1 + 1] : 1;

    // In a buffer, the next chunk along d1 is offsetTable[d1] pixels further (CUDA's pitch), and
    // the next one along d1 + 1 is the buffer size along d1 chunks further (CUDA's ysize).
    const size_t      inPitch = inImage->GetOffsetTable()[d1] * sizeof(TPixel);
    const size_t      outPitch = outImage->GetOffsetTable()[d1] * sizeof(TPixel);
    cudaMemcpy3DParms copy{};
    copy.kind = kind;
    copy.extent = make_cudaExtent(numberOfPixel * sizeof(TPixel), chunksAlongD1, chunksAlongD2);
    copy.srcPtr = make_cudaPitchedPtr(nullptr, inPitch, inPitch, inBufferedRegion.GetSize(d1));
    copy.dstPtr = make_cudaPitchedPtr(nullptr, outPitch, outPitch, outBufferedRegion.GetSize(d1));

    // One copy for each index of the region in the dimensions after d1 + 1, if any.
    RegionType copyStarts = inRegion;
    for (unsigned int i = 0; i < std::min(d1 + 2, VImageDimension); ++i)
    {
      copyStarts.SetSize(i, 1);
    }
    const auto inToOut = outRegion.GetIndex() - inRegion.GetIndex();
    for (const auto & inIndex : ImageRegionIndexRange<VImageDimension>(copyStarts))
    {
      copy.srcPtr.ptr = const_cast<TPixel *>(in + inImage->ComputeOffset(inIndex));
      copy.dstPtr.ptr = out + outImage->ComputeOffset(inIndex + inToOut);
      CUDA_CHECK(cudaMemcpy3D(&copy));
    }
  }
};
} // namespace itk

#endif // itkCudaImageAlgorithm_h

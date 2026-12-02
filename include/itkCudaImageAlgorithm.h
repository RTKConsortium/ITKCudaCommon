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
   * The regions must be inside the buffered regions of their images and must not overlap. As
   * in itk::ImageAlgorithm::Copy(), the pixels are copied in chunks of contiguous memory, but
   * each cudaMemcpy3D() also copies the rows and slices of chunks along the next two
   * dimensions, so that a region of up to three dimensions takes a single copy. The copies are
   * enqueued on the default stream of the current device.
   */
  template <typename TPixel, unsigned int VImageDimension>
  static void
  Copy(const CudaImage<TPixel, VImageDimension> * inImage,
       CudaImage<TPixel, VImageDimension> *       outImage,
       const ImageRegion<VImageDimension> &       inRegion,
       const ImageRegion<VImageDimension> &       outRegion)
  {
    using RegionType = ImageRegion<VImageDimension>;
    using IndexType = Index<VImageDimension>;

    // itk::ImageAlgorithm::Copy() copies regions of different sizes pixel by pixel instead.
    if (inRegion.GetSize() != outRegion.GetSize())
      itkGenericExceptionMacro("Cannot copy a region of size " << inRegion.GetSize() << " into a region of size "
                                                               << outRegion.GetSize());
    if (inRegion.GetNumberOfPixels() == 0)
      return;
    if (!inImage->GetBufferedRegion().IsInside(inRegion) || !outImage->GetBufferedRegion().IsInside(outRegion))
      itkGenericExceptionMacro("The regions of a CUDA copy must be inside the buffered regions");

    const auto * in = static_cast<const TPixel *>(inImage->GetCudaDataManager()->GetConstGPUBufferPointer());
    auto *       out = static_cast<TPixel *>(outImage->GetCudaDataManager()->GetGPUBufferPointer());

    const RegionType & inBufferedRegion = inImage->GetBufferedRegion();
    const RegionType & outBufferedRegion = outImage->GetBufferedRegion();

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

    // Unlike itk::ImageAlgorithm::Copy(), each copy also covers the rows and the slices of
    // chunks along the next two dimensions. In a buffer, rows are separated by all its pixels
    // in the previous dimensions, and slices by its rows.
    const unsigned int rowDirection = movingDirection;
    cudaMemcpy3DParms  copy{};
    copy.kind = cudaMemcpyDeviceToDevice;
    if (rowDirection < RegionType::ImageDimension)
    {
      const unsigned int sliceDirection = rowDirection + 1;
      copy.extent = make_cudaExtent(numberOfPixel * sizeof(TPixel),
                                    inRegion.GetSize(rowDirection),
                                    sliceDirection < RegionType::ImageDimension ? inRegion.GetSize(sliceDirection) : 1);
      movingDirection = std::min(rowDirection + 2, RegionType::ImageDimension);
    }
    const auto pitchedPointer = [rowDirection](const TPixel * buffer, const auto * image) {
      const auto rowLength = static_cast<size_t>(image->GetOffsetTable()[rowDirection]);
      return make_cudaPitchedPtr(const_cast<TPixel *>(buffer),
                                 rowLength * sizeof(TPixel),
                                 rowLength,
                                 image->GetBufferedRegion().GetSize(rowDirection));
    };

    IndexType inCurrentIndex = inRegion.GetIndex();
    IndexType outCurrentIndex = outRegion.GetIndex();

    while (inRegion.IsInside(inCurrentIndex))
    {
      size_t inOffset = 0; // in pixels
      size_t outOffset = 0;

      size_t inSubDimensionQuantity = 1; // in pixels
      size_t outSubDimensionQuantity = 1;

      for (unsigned int i = 0; i < RegionType::ImageDimension; ++i)
      {
        inOffset += inSubDimensionQuantity * static_cast<size_t>(inCurrentIndex[i] - inBufferedRegion.GetIndex(i));
        inSubDimensionQuantity *= inBufferedRegion.GetSize(i);

        outOffset += outSubDimensionQuantity * static_cast<size_t>(outCurrentIndex[i] - outBufferedRegion.GetIndex(i));
        outSubDimensionQuantity *= outBufferedRegion.GetSize(i);
      }

      const TPixel * inBuffer = in + inOffset;
      TPixel *       outBuffer = out + outOffset;

      // A single chunk is copied as such, since its rows would be the whole buffer.
      if (rowDirection == RegionType::ImageDimension)
      {
        CUDA_CHECK(cudaMemcpy(outBuffer, inBuffer, numberOfPixel * sizeof(TPixel), cudaMemcpyDeviceToDevice));
      }
      else
      {
        copy.srcPtr = pitchedPointer(inBuffer, inImage);
        copy.dstPtr = pitchedPointer(outBuffer, outImage);
        CUDA_CHECK(cudaMemcpy3D(&copy));
      }

      if (movingDirection == RegionType::ImageDimension)
      {
        break;
      }

      // increment index to next chunk
      ++inCurrentIndex[movingDirection];
      for (unsigned int i = movingDirection; i + 1 < RegionType::ImageDimension; ++i)
      {
        // When reaching the end of the moving index in the copy region
        // dimension, carry to higher dimensions.
        if (static_cast<SizeValueType>(inCurrentIndex[i] - inRegion.GetIndex(i)) >= inRegion.GetSize(i))
        {
          inCurrentIndex[i] = inRegion.GetIndex(i);
          ++inCurrentIndex[i + 1];
        }
      }

      // increment index to next chunk
      ++outCurrentIndex[movingDirection];
      for (unsigned int i = movingDirection; i + 1 < RegionType::ImageDimension; ++i)
      {
        if (static_cast<SizeValueType>(outCurrentIndex[i] - outRegion.GetIndex(i)) >= outRegion.GetSize(i))
        {
          outCurrentIndex[i] = outRegion.GetIndex(i);
          ++outCurrentIndex[i + 1];
        }
      }
    }
  }
};
} // namespace itk

#endif // itkCudaImageAlgorithm_h

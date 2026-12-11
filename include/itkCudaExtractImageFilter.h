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

#ifndef itkCudaExtractImageFilter_h
#define itkCudaExtractImageFilter_h

#include "itkCudaImageToImageFilter.h"
#include "itkExtractImageFilter.h"

namespace itk
{
/** \class CudaExtractImageFilter
 *
 * \brief CUDA implementation of itk::ExtractImageFilter.
 *
 * The input and the output have the same CUDA image type, so no dimension is collapsed; use
 * itk::ExtractImageFilter to collapse dimensions. The output geometry is the one of
 * itk::ExtractImageFilter. On the GPU, the pixels of the output requested region are copied
 * with CudaImageAlgorithm::Copy(), which transfers only these pixels from an input that is up
 * to date only on the CPU. Running in place, where nothing is copied, and CPU execution use
 * itk::ExtractImageFilter.
 *
 * \ingroup ITKCudaCommon
 */
template <class TImage>
class ITK_TEMPLATE_EXPORT CudaExtractImageFilter
  : public CudaImageToImageFilter<TImage, TImage, ExtractImageFilter<TImage, TImage>>
{
public:
  /** Standard class type alias. */
  using Self = CudaExtractImageFilter;
  using Superclass = CudaImageToImageFilter<TImage, TImage, ExtractImageFilter<TImage, TImage>>;
  using Pointer = SmartPointer<Self>;
  using ConstPointer = SmartPointer<const Self>;

  itkNewMacro(Self);

  /** Run-time type information (and related methods). */
  itkOverrideGetNameOfClassMacro(CudaExtractImageFilter);

  ITK_DISALLOW_COPY_AND_MOVE(CudaExtractImageFilter);

protected:
  CudaExtractImageFilter() = default;
  ~CudaExtractImageFilter() override = default;

  void
  GPUGenerateData() override;
};
} // end namespace itk

#ifndef ITK_MANUAL_INSTANTIATION
#  include "itkCudaExtractImageFilter.hxx"
#endif

#endif

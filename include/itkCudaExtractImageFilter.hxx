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

#ifndef itkCudaExtractImageFilter_hxx
#define itkCudaExtractImageFilter_hxx

#include "itkCudaImageAlgorithm.h"

namespace itk
{
template <class TImage>
void
CudaExtractImageFilter<TImage>::GPUGenerateData()
{
  // Running in place leaves nothing to copy: itk::ExtractImageFilter::GenerateData() then
  // only restores the largest possible region of the output, which grafting the input
  // replaced.
  if (this->GetRunningInPlace())
  {
    ExtractImageFilter<TImage, TImage>::GenerateData();
    return;
  }

  const auto &                outputRegion = this->GetOutput()->GetRequestedRegion();
  typename TImage::RegionType inputRegion;
  this->CallCopyOutputRegionToInputRegion(inputRegion, outputRegion);
  CudaImageAlgorithm::Copy(this->GetInput(), this->GetOutput(), inputRegion, outputRegion);
}
} // end namespace itk

#endif

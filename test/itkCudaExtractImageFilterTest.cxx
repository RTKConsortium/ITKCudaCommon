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

#include "itkCudaExtractImageFilter.h"
#include "itkImageRegionConstIteratorWithIndex.h"
#include "itkImageRegionIterator.h"
#include "itkTestingMacros.h"

namespace
{
using VolumeType = itk::CudaImage<float, 3>;

// A volume whose buffered region starts away from the origin, with distinct pixel values.
VolumeType::Pointer
MakeVolume()
{
  auto volume = VolumeType::New();
  volume->SetRegions(itk::ImageRegion<3>({ { 1, 2, 3 } }, { { 6, 5, 4 } }));
  volume->SetSpacing(itk::MakeVector(0.5, 2., 3.));
  volume->SetOrigin(itk::MakePoint(-1., 4., 2.5));
  volume->Allocate();
  float value = 0.f;
  for (itk::ImageRegionIterator<VolumeType> it(volume, volume->GetBufferedRegion()); !it.IsAtEnd(); ++it)
    it.Set(value++);
  return volume;
}

// Whether two outputs have the same geometry and the same pixels in their buffered regions.
bool
SameImages(const VolumeType * image, const VolumeType * expected)
{
  if (image->GetLargestPossibleRegion() != expected->GetLargestPossibleRegion() ||
      image->GetBufferedRegion() != expected->GetBufferedRegion() || image->GetOrigin() != expected->GetOrigin() ||
      image->GetSpacing() != expected->GetSpacing() || image->GetDirection() != expected->GetDirection())
  {
    std::cerr << "Different geometries:" << *image << *expected << std::endl;
    return false;
  }
  itk::ImageRegionConstIteratorWithIndex<VolumeType> it(image, image->GetBufferedRegion());
  itk::ImageRegionConstIteratorWithIndex<VolumeType> et(expected, expected->GetBufferedRegion());
  for (; !it.IsAtEnd(); ++it, ++et)
  {
    if (it.Get() != et.Get())
    {
      std::cerr << "Pixel " << it.GetIndex() << " is " << it.Get() << " instead of " << et.Get() << std::endl;
      return false;
    }
  }
  return true;
}

// Extract with the CUDA filter and with itk::ExtractImageFilter, possibly with an output
// requested region smaller than the extraction region, and compare the outputs.
bool
CheckExtraction(const itk::ImageRegion<3> & extraction, bool gpu, const itk::ImageRegion<3> * const requested = nullptr)
{
  using ReferenceType = itk::ExtractImageFilter<VolumeType, VolumeType>;
  const auto volume = MakeVolume();
  auto       filter = itk::CudaExtractImageFilter<VolumeType>::New();
  auto       reference = ReferenceType::New();
  filter->SetGPUEnabled(gpu);
  for (ReferenceType * extract : { static_cast<ReferenceType *>(filter.GetPointer()), reference.GetPointer() })
  {
    extract->SetInput(volume);
    extract->SetExtractionRegion(extraction);
    extract->UpdateOutputInformation();
    if (requested != nullptr)
      extract->GetOutput()->SetRequestedRegion(*requested);
    extract->Update();
  }

  // The input is only up to date on the CPU: only the extracted pixels are uploaded.
  if (!volume->GetCudaDataManager()->IsGPUBufferDirty())
  {
    std::cerr << "The input was uploaded." << std::endl;
    return false;
  }
  return SameImages(filter->GetOutput(), reference->GetOutput());
}
} // namespace

int
itkCudaExtractImageFilterTest(int, char *[])
{
  const itk::ImageRegion<3> subVolume({ { 2, 3, 4 } }, { { 4, 2, 3 } });
  for (const bool gpu : { true, false })
  {
    // A sub-volume, and a part of it as when a downstream filter requests less.
    ITK_TEST_EXPECT_TRUE(CheckExtraction(subVolume, gpu));
    const itk::ImageRegion<3> part({ { 3, 3, 5 } }, { { 2, 2, 2 } });
    ITK_TEST_EXPECT_TRUE(CheckExtraction(subVolume, gpu, &part));

    // A slice and a column, one pixel thick, such as one projection of a stack.
    ITK_TEST_EXPECT_TRUE(CheckExtraction(itk::ImageRegion<3>({ { 2, 4, 3 } }, { { 4, 1, 3 } }), gpu));
    ITK_TEST_EXPECT_TRUE(CheckExtraction(itk::ImageRegion<3>({ { 5, 2, 3 } }, { { 1, 5, 4 } }), gpu));
  }

  // When the extraction region is the buffered region of the input, the filter can run in
  // place: the output then shares the buffer of the input and nothing is copied.
  auto volume = MakeVolume();
  auto expected = MakeVolume();
  auto filter = itk::CudaExtractImageFilter<VolumeType>::New();
  filter->SetInput(volume);
  filter->SetExtractionRegion(volume->GetBufferedRegion());
  filter->InPlaceOn();
  const void * inputBuffer = volume->GetCudaDataManager()->GetConstGPUBufferPointer();
  filter->Update();
  ITK_TEST_EXPECT_EQUAL(filter->GetOutput()->GetCudaDataManager()->GetConstGPUBufferPointer(), inputBuffer);
  ITK_TEST_EXPECT_TRUE(SameImages(filter->GetOutput(), expected));

  // The same in a pipeline where the input buffers only the extraction region of a larger
  // image: the largest possible region of the output, which grafting the input replaced,
  // must be the extraction region again.
  auto upstream = itk::ExtractImageFilter<VolumeType, VolumeType>::New();
  upstream->SetInput(MakeVolume());
  upstream->SetExtractionRegion(expected->GetLargestPossibleRegion());
  auto inPlace = itk::CudaExtractImageFilter<VolumeType>::New();
  inPlace->SetInput(upstream->GetOutput());
  inPlace->SetExtractionRegion(subVolume);
  inPlace->InPlaceOn();
  auto reference = itk::ExtractImageFilter<VolumeType, VolumeType>::New();
  reference->SetInput(expected);
  reference->SetExtractionRegion(subVolume);
  inPlace->Update();
  reference->Update();
  // Running in place released the input, whose buffer the output now owns.
  ITK_TEST_EXPECT_EQUAL(upstream->GetOutput()->GetBufferedRegion().GetNumberOfPixels(), 0);
  ITK_TEST_EXPECT_TRUE(SameImages(inPlace->GetOutput(), reference->GetOutput()));

  ITK_EXERCISE_BASIC_OBJECT_METHODS(filter, CudaExtractImageFilter, CudaImageToImageFilter);

  std::cout << "CUDA extract image filter tests passed." << std::endl;
  return EXIT_SUCCESS;
}

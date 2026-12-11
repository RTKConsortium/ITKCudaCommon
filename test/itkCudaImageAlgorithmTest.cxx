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

#include "itkCudaImageAlgorithm.h"
#include "itkImageAlgorithm.h"
#include "itkImageRegionConstIteratorWithIndex.h"
#include "itkImageRegionIterator.h"
#include "itkTestingMacros.h"

namespace
{
template <unsigned int VDimension>
itk::ImageRegion<VDimension>
MakeRegion(const itk::Index<VDimension> & index, const itk::Size<VDimension> & size)
{
  return itk::ImageRegion<VDimension>(index, size);
}

// An image whose pixels hold distinct values from base, so that a misplaced pixel is detected.
template <unsigned int VDimension>
typename itk::CudaImage<float, VDimension>::Pointer
MakeImage(const itk::ImageRegion<VDimension> & buffered, float base)
{
  auto image = itk::CudaImage<float, VDimension>::New();
  image->SetRegions(buffered);
  image->Allocate();
  float value = base;
  for (itk::ImageRegionIterator<itk::CudaImage<float, VDimension>> it(image, buffered); !it.IsAtEnd(); ++it)
    it.Set(value++);
  return image;
}

// Copy on the GPU and with itk::ImageAlgorithm::Copy() on the CPU, and compare the whole
// output buffers, so that pixels written outside the output region are detected too. The input
// is only up to date on the CPU, or on the GPU as the output of a CUDA filter.
template <unsigned int VDimension>
bool
CheckCopy(const itk::ImageRegion<VDimension> & inBuffered,
          const itk::ImageRegion<VDimension> & inRegion,
          const itk::ImageRegion<VDimension> & outBuffered,
          const itk::ImageRegion<VDimension> & outRegion,
          bool                                 inputOnGPU = false)
{
  const auto input = MakeImage(inBuffered, 0.f);
  if (inputOnGPU)
    input->GetCudaDataManager()->GetGPUBufferPointer();
  const auto output = MakeImage(outBuffered, -1000.f);
  const auto expected = MakeImage(outBuffered, -1000.f);
  itk::CudaImageAlgorithm::Copy(input.GetPointer(), output.GetPointer(), inRegion, outRegion);

  // The input is copied from where it is up to date, without transferring it. Checked before
  // the copy on the CPU below, which downloads an input up to date on the GPU.
  const auto manager = input->GetCudaDataManager();
  if (inputOnGPU ? !manager->IsCPUBufferDirty() : !manager->IsGPUBufferDirty())
  {
    std::cerr << "The input was transferred." << std::endl;
    return false;
  }
  itk::ImageAlgorithm::Copy(input.GetPointer(), expected.GetPointer(), inRegion, outRegion);

  using OutputImageType = itk::CudaImage<float, VDimension>;
  itk::ImageRegionConstIteratorWithIndex<OutputImageType> ot(output, outBuffered);
  itk::ImageRegionConstIteratorWithIndex<OutputImageType> et(expected, outBuffered);
  for (; !ot.IsAtEnd(); ++ot, ++et)
  {
    if (ot.Get() != et.Get())
    {
      std::cerr << "Pixel " << ot.GetIndex() << " is " << ot.Get() << " instead of " << et.Get() << std::endl;
      return false;
    }
  }
  return true;
}
} // namespace

int
itkCudaImageAlgorithmTest(int, char *[])
{
  using Index2 = itk::Index<2>;
  using Index3 = itk::Index<3>;
  using Index4 = itk::Index<4>;
  using Size2 = itk::Size<2>;
  using Size3 = itk::Size<3>;
  using Size4 = itk::Size<4>;

  // A sub-region between buffered regions that start away from the origin, with shorter rows
  // and slices than both buffers.
  const auto inBuffered = MakeRegion(Index3{ { 2, 1, 3 } }, Size3{ { 7, 5, 4 } });
  const auto outBuffered = MakeRegion(Index3{ { -1, 0, 2 } }, Size3{ { 6, 4, 3 } });
  ITK_TEST_EXPECT_TRUE(CheckCopy(inBuffered,
                                 MakeRegion(Index3{ { 3, 2, 4 } }, Size3{ { 4, 3, 2 } }),
                                 outBuffered,
                                 MakeRegion(Index3{ { 0, 1, 2 } }, Size3{ { 4, 3, 2 } })));
  ITK_TEST_EXPECT_TRUE(CheckCopy(inBuffered,
                                 MakeRegion(Index3{ { 3, 2, 4 } }, Size3{ { 4, 3, 2 } }),
                                 outBuffered,
                                 MakeRegion(Index3{ { 0, 1, 2 } }, Size3{ { 4, 3, 2 } }),
                                 true));

  // A whole buffer, which is a single chunk, and full rows, whose chunks span two dimensions.
  ITK_TEST_EXPECT_TRUE(CheckCopy(inBuffered, inBuffered, inBuffered, inBuffered));
  ITK_TEST_EXPECT_TRUE(CheckCopy(inBuffered, inBuffered, inBuffered, inBuffered, true));
  ITK_TEST_EXPECT_TRUE(CheckCopy(inBuffered,
                                 MakeRegion(Index3{ { 2, 2, 4 } }, Size3{ { 7, 2, 3 } }),
                                 MakeRegion(Index3{ { 0, 0, 0 } }, Size3{ { 7, 4, 3 } }),
                                 MakeRegion(Index3{ { 0, 1, 0 } }, Size3{ { 7, 2, 3 } })));

  // A slice, and a column of one pixel per row.
  ITK_TEST_EXPECT_TRUE(CheckCopy(inBuffered,
                                 MakeRegion(Index3{ { 3, 4, 3 } }, Size3{ { 4, 1, 3 } }),
                                 outBuffered,
                                 MakeRegion(Index3{ { 0, 2, 2 } }, Size3{ { 4, 1, 3 } })));
  ITK_TEST_EXPECT_TRUE(CheckCopy(inBuffered,
                                 MakeRegion(Index3{ { 5, 2, 3 } }, Size3{ { 1, 3, 4 } }),
                                 MakeRegion(Index3{ { 0, 0, 0 } }, Size3{ { 2, 4, 5 } }),
                                 MakeRegion(Index3{ { 1, 0, 1 } }, Size3{ { 1, 3, 4 } })));

  // Two dimensions, and four, which take one copy per position in the fourth dimension.
  ITK_TEST_EXPECT_TRUE(CheckCopy(MakeRegion(Index2{ { 1, -2 } }, Size2{ { 5, 6 } }),
                                 MakeRegion(Index2{ { 2, -1 } }, Size2{ { 4, 3 } }),
                                 MakeRegion(Index2{ { 0, 0 } }, Size2{ { 4, 4 } }),
                                 MakeRegion(Index2{ { 0, 1 } }, Size2{ { 4, 3 } })));
  ITK_TEST_EXPECT_TRUE(CheckCopy(MakeRegion(Index4{ { 0, 0, 0, 0 } }, Size4{ { 5, 4, 3, 3 } }),
                                 MakeRegion(Index4{ { 1, 1, 1, 1 } }, Size4{ { 3, 2, 2, 2 } }),
                                 MakeRegion(Index4{ { 0, 0, 0, 0 } }, Size4{ { 4, 3, 2, 3 } }),
                                 MakeRegion(Index4{ { 1, 0, 0, 1 } }, Size4{ { 3, 2, 2, 2 } })));

  // Regions of different sizes, even with the same number of pixels, regions outside the
  // buffered regions, and empty regions.
  const auto input = MakeImage(inBuffered, 0.f);
  auto       output = MakeImage(outBuffered, 0.f);
  ITK_TRY_EXPECT_EXCEPTION(itk::CudaImageAlgorithm::Copy(input.GetPointer(),
                                                         output.GetPointer(),
                                                         MakeRegion(Index3{ { 2, 1, 3 } }, Size3{ { 4, 3, 1 } }),
                                                         MakeRegion(Index3{ { -1, 0, 2 } }, Size3{ { 3, 4, 1 } })));
  ITK_TRY_EXPECT_EXCEPTION(itk::CudaImageAlgorithm::Copy(input.GetPointer(),
                                                         output.GetPointer(),
                                                         MakeRegion(Index3{ { 0, 1, 3 } }, Size3{ { 4, 3, 1 } }),
                                                         MakeRegion(Index3{ { -1, 0, 2 } }, Size3{ { 4, 3, 1 } })));
  ITK_TRY_EXPECT_NO_EXCEPTION(itk::CudaImageAlgorithm::Copy(input.GetPointer(),
                                                            output.GetPointer(),
                                                            MakeRegion(Index3{ { 2, 1, 3 } }, Size3{ { 0, 3, 1 } }),
                                                            MakeRegion(Index3{ { -1, 0, 2 } }, Size3{ { 0, 3, 1 } })));

  std::cout << "CUDA image algorithm tests passed." << std::endl;
  return EXIT_SUCCESS;
}

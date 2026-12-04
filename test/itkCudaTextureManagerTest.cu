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

#include "itkCudaTextureManager.h"
#include "itkCudaUtil.h"
#include "itkTestingMacros.h"

#include <thrust/device_vector.h>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <vector>

namespace
{
using Manager = itk::CudaTextureManager;
using Extent = itk::Size<3>;
using DeviceVector = thrust::device_vector<float>;

constexpr unsigned int MaxComponents = 16;

constexpr Extent Volume{ { 2, 2, 2 } };
// Distinct sides catch swapped axes and wrong pitches.
constexpr Extent Box{ { 3, 2, 4 } };

Manager::Pointer
MakeManager(unsigned int           textureType = cudaTextureType3D,
            cudaTextureAddressMode addressMode = cudaAddressModeBorder,
            cudaTextureFilterMode  filterMode = cudaFilterModeLinear)
{
  auto manager = Manager::New();
  manager->SetTextureType(textureType);
  manager->SetAddressMode(addressMode);
  manager->SetFilterMode(filterMode);
  return manager;
}

bool
IsLayered(const Manager * manager)
{
  return manager->GetTextureType() == cudaTextureType2DLayered;
}

const float *
Data(const DeviceVector & values)
{
  return thrust::raw_pointer_cast(values.data());
}

__global__ void
SampleTexture(Manager::TextureHandles<MaxComponents> handles,
              unsigned int                           component,
              bool                                   layered,
              float3                                 position,
              float *                                result)
{
  *result = layered ? tex2DLayered<float>(handles[component], position.x, position.y, static_cast<int>(position.z))
                    : tex3D<float>(handles[component], position.x, position.y, position.z);
}

__global__ void
Delay(long long cycles)
{
  const long long start = clock64();
  while (clock64() - start < cycles)
  {
  }
}

float
Sample(const Manager * manager, float3 position, unsigned int component = 0, cudaStream_t stream = nullptr)
{
  DeviceVector result(1);
  SampleTexture<<<1, 1, 0, stream>>>(manager->GetTextures<MaxComponents>(),
                                     component,
                                     IsLayered(manager),
                                     position,
                                     thrust::raw_pointer_cast(result.data()));
  itk::CudaCheckError(cudaGetLastError());
  itk::CudaCheckError(cudaStreamSynchronize(stream));
  return result[0];
}

// Upload distinct values on the stream and read each texel center back.
bool
CheckUpload(Manager * manager, const Extent & size, unsigned int components, float base, cudaStream_t stream = nullptr)
{
  const auto         count = size.CalculateProductOfElements();
  std::vector<float> pixels(count * components);
  std::iota(pixels.begin(), pixels.end(), base);
  DeviceVector input(pixels.size());
  // Delay the input so that work wrongly on the default stream reads it too early.
  if (stream != nullptr)
    Delay<<<1, 1, 0, stream>>>(100'000'000);
  itk::CudaCheckError(cudaMemcpyAsync(thrust::raw_pointer_cast(input.data()),
                                      pixels.data(),
                                      pixels.size() * sizeof(float),
                                      cudaMemcpyHostToDevice,
                                      stream));
  manager->Upload(size, Data(input), components, stream);

  const float zCenter = IsLayered(manager) ? 0.f : 0.5f;
  for (itk::SizeValueType i = 0; i < count; ++i)
  {
    const auto center =
      make_float3(i % size[0] + 0.5f, i / size[0] % size[1] + 0.5f, i / (size[0] * size[1]) + zCenter);
    for (unsigned int component = 0; component < components; ++component)
    {
      const float value = Sample(manager, center, component, stream);
      if (value != pixels[i * components + component])
      {
        std::cerr << "Component " << component << " of pixel " << i << " is " << value << " instead of "
                  << pixels[i * components + component] << std::endl;
        return false;
      }
    }
  }
  return true;
}

// Uploads refresh the pixels and keep the textures for the same extent.
int
CheckUploads()
{
  auto manager = MakeManager(cudaTextureType3D, cudaAddressModeClamp);
  ITK_TRY_EXPECT_EXCEPTION(manager->GetTexture());
  ITK_TRY_EXPECT_EXCEPTION(manager->GetTextures<1>());
  const DeviceVector tens(8, 10.f), twenties(8, 20.f), sixties(4, 60.f);
  ITK_TRY_EXPECT_EXCEPTION(manager->Upload(Extent{ { 0, 2, 2 } }, Data(tens)));
  ITK_TRY_EXPECT_EXCEPTION(manager->Upload(Volume, Data(tens), 0));
  ITK_TRY_EXPECT_EXCEPTION(manager->Upload(Volume, nullptr));

  const auto center = make_float3(0.5f, 0.5f, 0.5f);
  manager->Upload(Volume, Data(tens));
  const auto handle = manager->GetTexture();
  ITK_TEST_EXPECT_EQUAL(Sample(manager, center), 10.f);
  manager->Upload(Volume, Data(twenties));
  ITK_TEST_EXPECT_EQUAL(Sample(manager, center), 20.f);
  ITK_TEST_EXPECT_EQUAL(manager->GetTexture(), handle);

  // A volume takes the exact extent: the second slice clamps to the first.
  manager->Upload(Extent{ { 2, 2, 1 } }, Data(sixties));
  ITK_TEST_EXPECT_EQUAL(Sample(manager, make_float3(0.5f, 0.5f, 1.5f)), 60.f);

  // A failed allocation releases the textures.
  int device, maxWidth, maxWidthAlternate;
  itk::CudaCheckError(cudaGetDevice(&device));
  itk::CudaCheckError(cudaDeviceGetAttribute(&maxWidth, cudaDevAttrMaxTexture3DWidth, device));
  itk::CudaCheckError(cudaDeviceGetAttribute(&maxWidthAlternate, cudaDevAttrMaxTexture3DWidthAlt, device));
  const Extent tooWide{ { static_cast<itk::SizeValueType>(std::max(maxWidth, maxWidthAlternate)) + 1, 1, 1 } };
  ITK_TRY_EXPECT_EXCEPTION(manager->Upload(tooWide, Data(tens)));
  cudaGetLastError(); // clear the error
  ITK_TRY_EXPECT_EXCEPTION(manager->GetTexture());
  manager->Upload(Volume, Data(tens));
  ITK_TEST_EXPECT_EQUAL(Sample(manager, center), 10.f);
  return EXIT_SUCCESS;
}

// One texture per component; a layered texture keeps its storage for fewer layers.
int
CheckComponents()
{
  for (const unsigned int textureType : { cudaTextureType3D, cudaTextureType2DLayered })
  {
    auto manager = MakeManager(textureType);
    for (unsigned int components : { 3u, MaxComponents })
    {
      ITK_TEST_EXPECT_TRUE(CheckUpload(manager, Box, components, 0.f));
      ITK_TEST_EXPECT_EQUAL(manager->GetTexture(components - 1), manager->GetTextures<MaxComponents>()[components - 1]);
      ITK_TEST_EXPECT_EQUAL(manager->GetTextures<MaxComponents + 1>()[components], cudaTextureObject_t{});
      ITK_TRY_EXPECT_EXCEPTION(manager->GetTexture(components));
      ITK_TRY_EXPECT_EXCEPTION(manager->GetTextures<2>());
    }

    ITK_TEST_EXPECT_TRUE(CheckUpload(manager, Box, 1, 100.f));
    const auto handle = manager->GetTexture();
    ITK_TEST_EXPECT_TRUE(CheckUpload(manager, Extent{ { 3, 2, 1 } }, 1, 200.f));
    if (IsLayered(manager))
      ITK_TEST_EXPECT_EQUAL(manager->GetTexture(), handle);
    ITK_TEST_EXPECT_TRUE(CheckUpload(manager, Extent{ { 3, 2, 6 } }, 1, 300.f));
  }
  return EXIT_SUCCESS;
}

// Filtering and addressing of a 2x2x2 volume and of two 2x2 layers.
int
CheckSampling()
{
  const DeviceVector input(std::vector<float>{ 4.f, 8.f, 12.f, 16.f, 20.f, 24.f, 28.f, 32.f });
  struct Case
  {
    unsigned int           textureType;
    cudaTextureAddressMode addressMode;
    cudaTextureFilterMode  filterMode;
    float3                 position;
    float                  expected;
  };
  const Case cases[] = {
    // x = 0.75 is a quarter of the way from 4 to 8.
    { cudaTextureType3D, cudaAddressModeClamp, cudaFilterModePoint, { 0.75f, 0.5f, 0.5f }, 4.f },
    { cudaTextureType3D, cudaAddressModeClamp, cudaFilterModeLinear, { 0.75f, 0.5f, 0.5f }, 5.f },
    { cudaTextureType3D, cudaAddressModeClamp, cudaFilterModeLinear, { 1.f, 1.f, 1.f }, 18.f },
    // Half of the weight is outside the edge.
    { cudaTextureType3D, cudaAddressModeClamp, cudaFilterModeLinear, { 0.f, 0.5f, 0.5f }, 4.f },
    { cudaTextureType3D, cudaAddressModeBorder, cudaFilterModeLinear, { 0.f, 0.5f, 0.5f }, 2.f },
    // Layers are not blended.
    { cudaTextureType2DLayered, cudaAddressModeBorder, cudaFilterModeLinear, { 1.f, 1.f, 0.f }, 10.f },
    { cudaTextureType2DLayered, cudaAddressModeBorder, cudaFilterModeLinear, { 1.f, 1.f, 1.f }, 26.f },
    { cudaTextureType2DLayered, cudaAddressModeClamp, cudaFilterModeLinear, { 0.f, 0.5f, 0.f }, 4.f },
    { cudaTextureType2DLayered, cudaAddressModeBorder, cudaFilterModeLinear, { 0.f, 0.5f, 0.f }, 2.f },
  };
  for (const auto & test : cases)
  {
    auto manager = MakeManager(test.textureType, test.addressMode, test.filterMode);
    manager->Upload(Volume, Data(input));
    ITK_TEST_EXPECT_EQUAL(Sample(manager, test.position), test.expected);
  }
  return EXIT_SUCCESS;
}

// Defaults, settings applied at the next upload, and unsupported settings.
int
CheckSettings()
{
  auto manager = Manager::New();
  ITK_TEST_EXPECT_EQUAL(manager->GetTextureType(), static_cast<unsigned int>(cudaTextureType3D));
  ITK_TEST_EXPECT_EQUAL(manager->GetAddressMode(), cudaAddressModeBorder);
  ITK_TEST_EXPECT_EQUAL(manager->GetFilterMode(), cudaFilterModeLinear);
  const DeviceVector input(8, 4.f);
  const auto         edge = make_float3(0.f, 0.5f, 0.5f);
  manager->Upload(Volume, Data(input));
  ITK_TEST_EXPECT_EQUAL(Sample(manager, edge), 2.f);

  // The same value keeps the textures.
  const auto handle = manager->GetTexture();
  manager->SetAddressMode(cudaAddressModeBorder);
  manager->Upload(Volume, Data(input));
  ITK_TEST_EXPECT_EQUAL(manager->GetTexture(), handle);

  manager->SetAddressMode(cudaAddressModeClamp);
  ITK_TEST_EXPECT_EQUAL(Sample(manager, edge), 2.f);
  manager->Upload(Volume, Data(input));
  ITK_TEST_EXPECT_EQUAL(Sample(manager, edge), 4.f);

  // Rejected uploads keep the textures.
  const auto clampHandle = manager->GetTexture();
  manager->SetTextureType(cudaTextureType2D);
  ITK_TRY_EXPECT_EXCEPTION(manager->Upload(Volume, Data(input)));
  manager->SetTextureType(cudaTextureType2DLayered);
  manager->SetAddressMode(cudaAddressModeWrap);
  ITK_TRY_EXPECT_EXCEPTION(manager->Upload(Volume, Data(input)));
  ITK_TEST_EXPECT_EQUAL(manager->GetTexture(), clampHandle);
  std::cout << *manager;
  return EXIT_SUCCESS;
}

// Uploads and sampling on a non-blocking stream.
int
CheckStreams()
{
  cudaStream_t stream;
  itk::CudaCheckError(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto manager = MakeManager(cudaTextureType2DLayered);
  for (const float base : { 0.f, 100.f })
    ITK_TEST_EXPECT_TRUE(CheckUpload(manager, Box, 3, base, stream));
  itk::CudaCheckError(cudaStreamDestroy(stream));
  return EXIT_SUCCESS;
}
} // namespace

int
itkCudaTextureManagerTest(int, char *[])
{
  ITK_TEST_EXPECT_TRUE(CheckUploads() == EXIT_SUCCESS);
  ITK_TEST_EXPECT_TRUE(CheckComponents() == EXIT_SUCCESS);
  ITK_TEST_EXPECT_TRUE(CheckSampling() == EXIT_SUCCESS);
  ITK_TEST_EXPECT_TRUE(CheckSettings() == EXIT_SUCCESS);
  ITK_TEST_EXPECT_TRUE(CheckStreams() == EXIT_SUCCESS);

  std::cout << "CUDA texture manager tests passed." << std::endl;
  return EXIT_SUCCESS;
}

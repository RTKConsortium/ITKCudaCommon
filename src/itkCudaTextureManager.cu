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
#include <cuda_runtime.h>
#include <algorithm>

namespace
{
// Copy one component of interleaved pixels into a contiguous output.
__global__ void
GatherComponent(const float * input, unsigned int components, itk::SizeValueType numberOfPixels, float * output)
{
  const itk::SizeValueType stride = static_cast<itk::SizeValueType>(gridDim.x) * blockDim.x;
  for (itk::SizeValueType i = static_cast<itk::SizeValueType>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numberOfPixels;
       i += stride)
    output[i] = input[i * components];
}
} // namespace

namespace itk
{

CudaTextureManager::CudaTextureManager() = default;

CudaTextureManager::~CudaTextureManager() { this->Release(); }

void
CudaTextureManager::PrintSelf(std::ostream & os, Indent indent) const
{
  Superclass::PrintSelf(os, indent);
  os << indent << "TextureType: " << m_TextureType << std::endl;
  os << indent << "AddressMode: " << m_AddressMode << std::endl;
  os << indent << "FilterMode: " << m_FilterMode << std::endl;
  os << indent << "Device: " << m_Device << std::endl;
  os << indent << "Components: " << m_Textures.size() << std::endl;
  os << indent << "Size: " << m_Size << std::endl;
}

cudaTextureObject_t
CudaTextureManager::GetTexture(unsigned int component) const
{
  if (component >= m_Textures.size())
    itkExceptionMacro("CUDA texture component " << component << " is not allocated");
  return m_Textures[component].object;
}

void
CudaTextureManager::Release() noexcept
{
  if (m_Device < 0)
    return;
  // Free on the owning GPU, then restore the current one. On failure, m_Device stays set
  // and Allocate() reports it.
  int previousDevice;
  if (cudaGetDevice(&previousDevice) != cudaSuccess || cudaSetDevice(m_Device) != cudaSuccess)
    return;

  // Kernels may still sample the textures.
  cudaDeviceSynchronize();
  for (auto & texture : m_Textures)
  {
    if (texture.object != 0)
      cudaDestroyTextureObject(texture.object);
    if (texture.array != nullptr)
      cudaFreeArray(texture.array);
  }
  if (m_ComponentBuffer != nullptr)
    cudaFree(m_ComponentBuffer);
  cudaSetDevice(previousDevice);
  m_Textures.clear();
  m_Size.Fill(0);
  m_ComponentBuffer = nullptr;
  m_Device = -1;
}

void
CudaTextureManager::Allocate(const Size<3> & size, unsigned int components, int device)
{
  this->Release();
  if (m_Device >= 0)
    itkExceptionMacro("Cannot release CUDA texture resources on their owning device");
  m_Device = device;
  m_Size = size;
  try
  {
    m_Textures.resize(components);
    const auto extent = make_cudaExtent(size[0], size[1], size[2]);

    cudaTextureDesc description{};
    description.readMode = cudaReadModeElementType;
    description.filterMode = m_FilterMode;
    for (auto & axis : description.addressMode)
      axis = m_AddressMode;
    const auto format = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    for (auto & texture : m_Textures)
    {
      // CUDA arrays are the only storage of interpolated 3D and layered textures.
      CUDA_CHECK(cudaMalloc3DArray(&texture.array,
                                   &format,
                                   extent,
                                   m_TextureType == cudaTextureType2DLayered ? cudaArrayLayered : cudaArrayDefault));
      cudaResourceDesc resource{};
      resource.resType = cudaResourceTypeArray;
      resource.res.array.array = texture.array;
      CUDA_CHECK(cudaCreateTextureObject(&texture.object, &resource, &description, nullptr));
    }
    if (components > 1)
      CUDA_CHECK(cudaMalloc(&m_ComponentBuffer, size.CalculateProductOfElements() * sizeof(float)));
    m_AllocationTime.Modified();
  }
  catch (...)
  {
    this->Release();
    throw;
  }
}

void
CudaTextureManager::Upload(const Size<3> & size, const float * input, unsigned int components, cudaStream_t stream)
{
  const auto numberOfPixels = size.CalculateProductOfElements();
  if (numberOfPixels == 0)
    itkExceptionMacro("Invalid CUDA texture size " << size);
  if (components == 0)
    itkExceptionMacro("Invalid CUDA texture component count " << components);
  if (input == nullptr)
    itkExceptionMacro("Invalid CUDA texture input");
  if (m_TextureType != cudaTextureType3D && m_TextureType != cudaTextureType2DLayered)
    itkExceptionMacro("Unsupported CUDA texture type " << m_TextureType);
  // Other address modes need normalized coordinates.
  if (m_AddressMode != cudaAddressModeBorder && m_AddressMode != cudaAddressModeClamp)
    itkExceptionMacro("Unsupported CUDA texture address mode " << m_AddressMode);

  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  // A layered texture keeps its storage for fewer layers, e.g., a short last slab.
  const bool layersFit = m_TextureType == cudaTextureType2DLayered ? size[2] <= m_Size[2] : size[2] == m_Size[2];
  if (this->GetMTime() > m_AllocationTime.GetMTime() || m_Device != device || m_Textures.size() != components ||
      size[0] != m_Size[0] || size[1] != m_Size[1] || !layersFit)
    this->Allocate(size, components, device);

  // Gathers and copies are ordered on the stream, so the scratch buffer can be reused.
  constexpr unsigned int threadsPerBlock = 256;
  const auto             blocks =
    static_cast<unsigned int>(std::min<itk::SizeValueType>((numberOfPixels - 1) / threadsPerBlock + 1, 65535));
  for (unsigned int component = 0; component < components; ++component)
  {
    const float * source = input;
    if (components > 1)
    {
      // Much faster than a strided cudaMemcpy2D of 4-byte rows.
      GatherComponent<<<blocks, threadsPerBlock, 0, stream>>>(
        input + component, components, numberOfPixels, m_ComponentBuffer);
      CUDA_CHECK(cudaGetLastError());
      source = m_ComponentBuffer;
    }
    cudaMemcpy3DParms copy{};
    copy.srcPtr = make_cudaPitchedPtr(const_cast<float *>(source), size[0] * sizeof(float), size[0], size[1]);
    copy.dstArray = m_Textures[component].array;
    copy.extent = make_cudaExtent(size[0], size[1], size[2]);
    copy.kind = cudaMemcpyDeviceToDevice;
    CUDA_CHECK(cudaMemcpy3DAsync(&copy, stream));
  }
}

} // namespace itk

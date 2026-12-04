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

#ifndef itkCudaTextureManager_h
#define itkCudaTextureManager_h

// Omit ITK DLL annotations when compiling CUDA, as in RTK's CUDA utilities.
#if defined(__CUDACC__) && !defined(ITK_STATIC)
#  define ITK_STATIC
#  include "itkMacro.h"
#  undef ITK_STATIC
#endif

#include "CudaCommonExport.h"
#include "itkObject.h"
#include "itkObjectFactory.h"
#include "itkSize.h"
#include <cuda_runtime_api.h>
#include <vector>

namespace itk
{
/** \class CudaTextureManager
 * \brief Copies float GPU pixels into reusable CUDA textures, one per component.
 *
 * Textures are copies: they keep the pixels of the last Upload(). Coordinates are
 * unnormalized (texel centers at index + 0.5). Storage is reused for the same device,
 * extent and component count; a layered texture also keeps it for fewer layers, whose
 * extra layers must not be sampled. Settings take effect at the next upload.
 *
 * Uploads run on the given stream: the caller orders input writes before, and sampling
 * after, an upload. Reallocation and destruction synchronize the device.
 *
 * \ingroup CudaCommon
 */
// Members are exported instead of the class to avoid nvcc DLL warnings on Windows.
class CudaTextureManager : public Object
{
public:
  ITK_DISALLOW_COPY_AND_MOVE(CudaTextureManager);

  /** Standard class type alias. */
  using Self = CudaTextureManager;
  using Superclass = Object;
  using Pointer = SmartPointer<Self>;
  using ConstPointer = SmartPointer<const Self>;

  /** Method for creation through the object factory. */
  itkNewMacro(Self);

  /** Run-time type information (and related methods). */
  itkOverrideGetNameOfClassMacro(CudaTextureManager);

  /** Handles of the components, passed by value to kernels. Unused handles are zero. */
  template <unsigned int VNumberOfComponents>
  struct TextureHandles
  {
    __host__ __device__ cudaTextureObject_t
    operator[](unsigned int component) const
    {
      return m_Handles[component];
    }

    cudaTextureObject_t m_Handles[VNumberOfComponents]{};
  };

  /** cudaTextureType3D (default, sampled with tex3D()) or cudaTextureType2DLayered
   * (tex2DLayered(), never blends layers). */
  itkSetMacro(TextureType, unsigned int);
  itkGetConstMacro(TextureType, unsigned int);

  /** cudaAddressModeBorder (default, zero outside) or cudaAddressModeClamp. */
  itkSetMacro(AddressMode, cudaTextureAddressMode);
  itkGetConstMacro(AddressMode, cudaTextureAddressMode);

  /** cudaFilterModeLinear (default) or cudaFilterModePoint. */
  itkSetMacro(FilterMode, cudaTextureFilterMode);
  itkGetConstMacro(FilterMode, cudaTextureFilterMode);

  /** Copy the pixels into the textures, reallocating them if needed.
   * \param size Width, height, and depth or layer count.
   * \param input Device pointer to the pixels, x fastest, components interleaved.
   * \param components Number of floats per pixel.
   * \param stream CUDA stream of the copies. */
  CudaCommon_EXPORT void
  Upload(const Size<3> & size, const float * input, unsigned int components = 1, cudaStream_t stream = nullptr);

  /** Handle of a component, valid until the textures are reallocated or released. */
  CudaCommon_EXPORT cudaTextureObject_t
  GetTexture(unsigned int component = 0) const;

  /** Handles of all components, for a few components (kernel parameters are limited). */
  template <unsigned int VNumberOfComponents>
  TextureHandles<VNumberOfComponents>
  GetTextures() const
  {
    if (m_Textures.empty() || m_Textures.size() > VNumberOfComponents)
      itkExceptionMacro("Cannot get the handles of " << m_Textures.size() << " CUDA texture components in "
                                                     << VNumberOfComponents);
    TextureHandles<VNumberOfComponents> handles;
    for (unsigned int component = 0; component < m_Textures.size(); ++component)
      handles.m_Handles[component] = m_Textures[component].object;
    return handles;
  }

protected:
  CudaCommon_EXPORT
  CudaTextureManager();

  CudaCommon_EXPORT ~CudaTextureManager() override;

  CudaCommon_EXPORT void
  PrintSelf(std::ostream & os, Indent indent) const override;

private:
  struct Texture
  {
    cudaArray *         array{};
    cudaTextureObject_t object{};
  };

  void
  Release() noexcept;

  void
  Allocate(const Size<3> & size, unsigned int components, int device);

  unsigned int           m_TextureType{ cudaTextureType3D };
  cudaTextureAddressMode m_AddressMode{ cudaAddressModeBorder };
  cudaTextureFilterMode  m_FilterMode{ cudaFilterModeLinear };
  int                    m_Device{ -1 };
  Size<3>                m_Size{};
  std::vector<Texture>   m_Textures;
  float *                m_ComponentBuffer{}; // one component of vector pixels
  TimeStamp              m_AllocationTime;
};
} // namespace itk

#endif // itkCudaTextureManager_h

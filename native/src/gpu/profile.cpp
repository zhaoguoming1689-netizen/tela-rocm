#include "gpu/profile.h"

#include "core/check.h"
#include "core/os.h"
#include "core/parse.h"

#include <stdexcept>
#include <string>

namespace tela::gpu {

Facts read(int device) {
  if (!os::has_cuda_driver()) throw std::runtime_error("gpu::read: no CUDA driver");
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  Facts facts;
  facts.cc = props.major * 10 + props.minor;
  facts.sms = props.multiProcessorCount;
  facts.l2 = props.l2CacheSize > 0 ? std::size_t(props.l2CacheSize) : 0;
#if defined(TELA_ROCM)
  facts.persisting_l2_max = 0;
#else
  facts.persisting_l2_max = props.persistingL2CacheMaxSize > 0 ? std::size_t(props.persistingL2CacheMaxSize) : 0;
#endif
  facts.smem_per_sm = props.sharedMemPerMultiprocessor;
  facts.smem = props.sharedMemPerBlockOptin;
  facts.vram = props.totalGlobalMem;
#if defined(TELA_ROCM)
  facts.persisting_l2_max = 0;
#endif
  facts.has_fp8 =
#if defined(TELA_ROCM)
      false;
#else
      facts.cc >= 89;
#endif
  facts.has_fp4 =
#if defined(TELA_ROCM)
      false;
#else
      facts.cc == 120 || facts.cc == 121;
#endif
  facts.is_integrated = props.integrated != 0;
  facts.is_wddm = resolve_is_wddm(os::k_is_windows, os::is_wsl(), facts.is_integrated, props.tccDriver);
  return facts;
}

std::string device_name(int device) {
  if (!os::has_cuda_driver()) throw std::runtime_error("gpu::device_name: no CUDA driver");
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  return parse::clean_gpu_name(props.name);
}

bool has_fp4_device(int device) noexcept {
#if defined(TELA_ROCM)
  (void)device;
  return false;
#else
  if (!os::has_cuda_driver()) return false;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int cc = prop.major * 10 + prop.minor;
  return cc == 120 || cc == 121;
#endif
}

}  // namespace tela::gpu

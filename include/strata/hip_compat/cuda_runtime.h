#pragma once
// Included only by STRATA_ENABLE_HIP builds. CUDA builds use NVIDIA headers.
#if defined(_WIN32)
// hip_runtime.h pulls in <windows.h> on Windows: keep its min/max macros and the rarely used APIs out of the engine.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
// Do not let HIP's legacy macro corrupt libstdc++ attribute names.
#ifdef __noinline__
#undef __noinline__
#endif
#define hggcDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define hggcDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define hggcDevAttrClockRate hipDeviceAttributeClockRate
#define hggcDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define hggcDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define hggcDevAttrIntegrated hipDeviceAttributeIntegrated
#define hggcDeviceGetAttribute hipDeviceGetAttribute
#define hggcDeviceCanAccessPeer hipDeviceCanAccessPeer
#define hggcDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define hggcDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define hggcDeviceProp hipDeviceProp_t
#define hggcDeviceSynchronize hipDeviceSynchronize
#define compatibleDriverGetVersion hipDriverGetVersion
#define hggcErrorNotReady hipErrorNotReady
#define hggcErrorMemoryAllocation hipErrorOutOfMemory
#define hggcErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define hggcErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define hggcError_t hipError_t
#define hggcEventCreate hipEventCreate
#define hggcEventCreateWithFlags hipEventCreateWithFlags
#define hggcEventDestroy hipEventDestroy
#define hggcEventDisableTiming hipEventDisableTiming
#define hggcEventBlockingSync hipEventBlockingSync
#define hggcEventElapsedTime hipEventElapsedTime
#define hggcEventQuery hipEventQuery
#define hggcEventRecord hipEventRecord
#define hggcEventSynchronize hipEventSynchronize
#define hggcEvent_t hipEvent_t
#define hggcFree hipFree
#if HIP_VERSION_MAJOR < 7
#define hggcFreeHost hipHostFree
#else
#define hggcFreeHost hipFreeHost
#endif
#define hggcFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define hggcFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define hggcGetDevice hipGetDevice
#define hggcGetDeviceCount hipGetDeviceCount
#define hggcGetDeviceProperties hipGetDeviceProperties
#define hggcGetErrorString hipGetErrorString
#define hggcGetLastError hipGetLastError
#define hggcGraphDestroy hipGraphDestroy
#define hggcGraphExecDestroy hipGraphExecDestroy
#define hggcGraphExec_t hipGraphExec_t
#define hggcGraphGetNodes hipGraphGetNodes
#define hggcGraphLaunch hipGraphLaunch
#define hggcGraphUpload hipGraphUpload
#define hggcGraph_t hipGraph_t
#define hggcHostAlloc hipHostMalloc
#if HIP_VERSION_MAJOR < 7
#define hggcHostAllocDefault hipHostMallocDefault
#define hggcHostAllocMapped hipHostMallocMapped
#define hggcHostAllocPortable hipHostMallocPortable
#else
#define hggcHostAllocDefault hipHostAllocDefault
#define hggcHostAllocMapped hipHostAllocMapped
#define hggcHostAllocPortable hipHostAllocPortable
#endif
#define hggcHostGetDevicePointer hipHostGetDevicePointer
#define hggcHostRegister hipHostRegister
#define hggcHostRegisterMapped hipHostRegisterMapped
#define hggcHostRegisterPortable hipHostRegisterPortable
#define hggcHostRegisterReadOnly hipHostRegisterReadOnly
#define hggcHostUnregister hipHostUnregister
#define hggcLaunchHostFunc hipLaunchHostFunc
#define hggcMalloc hipMalloc
#define hggcMallocHost(...) (::strata::hip_compat::malloc_host(__VA_ARGS__))
#if defined(_WIN32)
// Windows: hipMemGetInfo counts this process's own allocations only, so the desktop's and other programs' share of
// the card is invisible to it, and VRAM sized by it overfills the card (WDDM then moves memory out to system RAM and
// the GPU slows down).  Its free figure is lowered by what Windows' video memory budget for this process withholds
// (src/core/device.cu; STRATA_WDDM_BUDGET=0: hipMemGetInfo as it is).
namespace strata::hip_compat {
hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes);
}
#define hggcMemGetInfo ::strata::hip_compat::mem_get_info
#else
#define hggcMemGetInfo hipMemGetInfo
#endif
#define hggcMemcpy hipMemcpy
#define hggcMemcpy2DAsync hipMemcpy2DAsync
#define hggcMemcpyAsync hipMemcpyAsync
#define hggcMemcpyPeerAsync hipMemcpyPeerAsync
#define hggcMemcpyPeer hipMemcpyPeer
#define hggcMemcpyDefault hipMemcpyDefault
#define hggcMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define hggcMemcpyDeviceToHost hipMemcpyDeviceToHost
#define hggcMemcpyHostToDevice hipMemcpyHostToDevice
#define hggcMemset hipMemset
#define hggcMemsetAsync hipMemsetAsync
#define hggcPeekAtLastError hipPeekAtLastError
#define compatibleRuntimeGetVersion hipRuntimeGetVersion
#define hggcSetDevice hipSetDevice
#define hggcStreamBeginCapture hipStreamBeginCapture
#define hggcStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define hggcStreamCaptureStatus hipStreamCaptureStatus
#define hggcStreamCaptureStatusNone hipStreamCaptureStatusNone
#define hggcStreamCreate hipStreamCreate
#define hggcStreamCreateWithFlags hipStreamCreateWithFlags
#define hggcStreamDestroy hipStreamDestroy
#define hggcStreamEndCapture hipStreamEndCapture
#define hggcStreamIsCapturing hipStreamIsCapturing
#define hggcStreamNonBlocking hipStreamNonBlocking
#define hggcStreamQuery hipStreamQuery
#define hggcStreamSynchronize hipStreamSynchronize
#define hggcStreamWaitEvent hipStreamWaitEvent
#define hggcStream_t hipStream_t
#define hggcSuccess hipSuccess

namespace strata::hip_compat {
template <typename T>
inline hipError_t malloc_host(T** pointer, size_t bytes) {
    return hipHostMalloc(reinterpret_cast<void**>(pointer), bytes, hipHostMallocDefault);
}
}  // namespace strata::hip_compat

template <typename Kernel>
inline hipError_t hggcFuncSetAttribute(Kernel kernel, hipFuncAttribute attribute, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attribute, value);
}
inline hipError_t hggcGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline hipError_t hggcGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                     hipGraphNode_t* error, char* log, size_t size) {
    return hipGraphInstantiate(exec, graph, error, log, size);
}
#define __trap() __builtin_trap()   // the compiled-out sm_80 paths (never selected on AMD)
#define hggcMemcpyToSymbol(symbol, ...) hipMemcpyToSymbol(HIP_SYMBOL(symbol), __VA_ARGS__)
#define hggcMemcpyFromSymbol(dst, symbol, ...) hipMemcpyFromSymbol(dst, HIP_SYMBOL(symbol), __VA_ARGS__)

#include "intrinsics.hpp"

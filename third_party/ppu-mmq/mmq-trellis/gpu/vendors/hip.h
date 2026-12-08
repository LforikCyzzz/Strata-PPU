#pragma once

#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#ifdef GGML_USE_NCCL
#include <rccl/rccl.h>
#endif // GGML_USE_NCCL


#define ACBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define ACBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#define ACBLAS_OP_N HIPBLAS_OP_N
#define ACBLAS_OP_T HIPBLAS_OP_T
#define ACBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define ACBLAS_TF32_TENSOR_OP_MATH 0
#define HGGC_R_16F  HIPBLAS_R_16F
#define HGGC_R_16BF HIPBLAS_R_16B
#define HGGC_R_32F  HIPBLAS_R_32F
#define ACBLAS_SIDE_RIGHT HIPBLAS_SIDE_RIGHT
#define ACBLAS_FILL_MODE_UPPER HIPBLAS_FILL_MODE_UPPER
#define ACBLAS_DIAG_NON_UNIT HIPBLAS_DIAG_NON_UNIT
#define HG_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED hipDeviceAttributeVirtualMemoryManagementSupported
#define HG_MEM_ALLOC_GRANULARITY_RECOMMENDED hipMemAllocationGranularityRecommended
#define HG_MEM_ALLOCATION_TYPE_PINNED hipMemAllocationTypePinned
#define HG_MEM_LOCATION_TYPE_DEVICE hipMemLocationTypeDevice
#define HG_MEM_ACCESS_FLAGS_PROT_READWRITE hipMemAccessFlagsProtReadWrite
#define CU_CHECK(fn) {hipError_t err = fn; if(err != hipSuccess) { GGML_ABORT("HipVMM Failure: %s\n", hipGetErrorString(err)); }}
#define __shfl_sync(mask, var, laneMask, width) __shfl(var, laneMask, width)
#define __shfl_up_sync(mask, var, laneMask, width) __shfl_up(var, laneMask, width)
#define __shfl_xor_sync(mask, var, laneMask, width) __shfl_xor(var, laneMask, width)
#define __all_sync(mask, var) __all(var)
#define __any_sync(mask, var) __any(var)
#define acblasStrsmBatched hipblasStrsmBatched
#define acblasCreate hipblasCreate
#define acblasDestroy hipblasDestroy
#define acblasGemmEx hipblasGemmEx
#define acblasGemmBatchedEx hipblasGemmBatchedEx
#define acblasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define acblasHandle_t hipblasHandle_t
#define acblasSetMathMode(handle, mode) ACBLAS_STATUS_SUCCESS
#define acblasSetStream hipblasSetStream
#define acblasSgemm hipblasSgemm
#define acblasSgemmBatched hipblasSgemmBatched
#define acblasSgemmStridedBatched hipblasSgemmStridedBatched
#define acblasStatus_t hipblasStatus_t
#define acblasOperation_t hipblasOperation_t
#define hggcDevAttrCooperativeLaunch hipDeviceAttributeCooperativeLaunch
#define hggcDeviceCanAccessPeer hipDeviceCanAccessPeer
#define hggcDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define hggcDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define hggcDeviceGetAttribute hipDeviceGetAttribute
#define hggcDeviceGetPCIBusId hipDeviceGetPCIBusId
#define hggcDeviceProp hipDeviceProp_t
#define hggcDeviceSynchronize hipDeviceSynchronize
#define hggcError_t hipError_t
#define hggcErrorMemoryAllocation hipErrorOutOfMemory
#define hggcErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define hggcErrorPeerAccessNotEnabled hipErrorPeerAccessNotEnabled
#define hggcEventCreateWithFlags hipEventCreateWithFlags
#define hggcEventDisableTiming hipEventDisableTiming
#define hggcEventRecord hipEventRecord
#define hggcEventSynchronize hipEventSynchronize
#define hggcEvent_t hipEvent_t
#define hggcEventDestroy hipEventDestroy
#define hggcFree hipFree
#define hggcFreeHost hipHostFree
#define hggcGetDevice hipGetDevice
#define hggcGetDeviceCount hipGetDeviceCount
#define hggcGetDeviceProperties hipGetDeviceProperties
#define hggcGetErrorString hipGetErrorString
#define hggcGetLastError hipGetLastError
#define hggcHostAlloc hipHostMalloc
#define hggcHostAllocPortable hipHostMallocPortable
#define hggcHostAllocMapped hipHostMallocMapped
#define hggcHostGetDevicePointer hipHostGetDevicePointer
#define hggcHostRegister hipHostRegister
#define hggcHostRegisterPortable hipHostRegisterPortable
#define hggcHostRegisterReadOnly hipHostRegisterReadOnly
#define hggcHostUnregister hipHostUnregister
#define hggcLaunchCooperativeKernel hipLaunchCooperativeKernel
#define hggcLaunchHostFunc hipLaunchHostFunc
#define hggcMalloc hipMalloc
#define hggcMallocHost(ptr, size) hipHostMalloc(ptr, size, hipHostMallocDefault)
#define hggcMallocManaged hipMallocManaged
#define hggcMemAdvise hipMemAdvise
#define hggcMemcpy hipMemcpy
#define hggcMemcpyAsync hipMemcpyAsync
#define hggcMemcpyPeerAsync hipMemcpyPeerAsync
#define hggcMemcpy2DAsync hipMemcpy2DAsync
#define hggcMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define hggcMemcpyDeviceToHost hipMemcpyDeviceToHost
#define hggcMemcpyHostToDevice hipMemcpyHostToDevice
#define hggcMemcpyKind hipMemcpyKind
#define hggcMemset hipMemset
#define hggcMemsetAsync hipMemsetAsync
#define hggcMemGetInfo hipMemGetInfo
#define hggcOccupancyMaxPotentialBlockSize hipOccupancyMaxPotentialBlockSize
#define hggcSetDevice hipSetDevice
#define hgDeviceGet hipDeviceGet
#define HGdevice hipDevice_t
#define HGdeviceptr hipDeviceptr_t
#define hgMemUnmap hipMemUnmap
#define HGmemAccessDesc hipMemAccessDesc
#define hgMemAddressFree hipMemAddressFree
#define hgMemRelease hipMemRelease
#define HGmemGenericAllocationHandle hipMemGenericAllocationHandle_t
#define hgMemCreate hipMemCreate
#define hgMemAddressReserve hipMemAddressReserve
#define hgMemMap hipMemMap
#define hgMemSetAccess hipMemSetAccess
#define hgMemGetAllocationGranularity hipMemGetAllocationGranularity
#define HGmemAllocationProp hipMemAllocationProp
#define hgDeviceGetAttribute hipDeviceGetAttribute
#define hggcStreamCreateWithFlags hipStreamCreateWithFlags
#define hggcStreamDestroy hipStreamDestroy
#define cudaStreamFireAndForget hipStreamFireAndForget
#define hggcStreamNonBlocking hipStreamNonBlocking
#define hggcStreamPerThread hipStreamPerThread
#define hggcStreamSynchronize hipStreamSynchronize
#define hggcStreamWaitEvent hipStreamWaitEvent
#define hggcGraphExec_t hipGraphExec_t
#define hggcGraphNode_t hipGraphNode_t
#define hggcKernelNodeParams hipKernelNodeParams
#define hggcKernelNodeParams hipKernelNodeParams
#define hggcGraphExecDestroy hipGraphExecDestroy
#define hggcGraphLaunch hipGraphLaunch
#define hggcErrorGraphExecUpdateFailure hipErrorGraphExecUpdateFailure
#define hggcGraphExecUpdateResult hipGraphExecUpdateResult
#define hggcGraphNodeType hipGraphNodeType
#define hggcGraphNodeTypeKernel hipGraphNodeTypeKernel
#define hggcGraphInstantiate hipGraphInstantiate
#define hggcStreamEndCapture hipStreamEndCapture
#define hggcGraphDestroy hipGraphDestroy
#define hggcGraphKernelNodeSetParams hipGraphKernelNodeSetParams
#define hggcErrorInvalidDeviceFunction hipErrorInvalidDeviceFunction
#define hggcGraphKernelNodeGetParams hipGraphKernelNodeGetParams
#define hggcGraphNodeGetType hipGraphNodeGetType
#define hggcGraphGetNodes hipGraphGetNodes
#define hggcGraphExecUpdate hipGraphExecUpdate
#define hggcStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define hggcStreamBeginCapture hipStreamBeginCapture
#define hggcGraph_t hipGraph_t
#define hggcStream_t hipStream_t
#define hggcSuccess hipSuccess
#define hggcOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define hggcFuncSetAttribute hipFuncSetAttribute
#define hggcFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define __trap() do { abort(); __builtin_unreachable(); } while(0)
#define ACBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define ACBLAS_STATUS_NOT_INITIALIZED HIPBLAS_STATUS_NOT_INITIALIZED
#define ACBLAS_STATUS_ALLOC_FAILED HIPBLAS_STATUS_ALLOC_FAILED
#define ACBLAS_STATUS_INVALID_VALUE HIPBLAS_STATUS_INVALID_VALUE
#define ACBLAS_STATUS_ARCH_MISMATCH HIPBLAS_STATUS_ARCH_MISMATCH
#define ACBLAS_STATUS_MAPPING_ERROR HIPBLAS_STATUS_MAPPING_ERROR
#define ACBLAS_STATUS_EXECUTION_FAILED HIPBLAS_STATUS_EXECUTION_FAILED
#define ACBLAS_STATUS_INTERNAL_ERROR HIPBLAS_STATUS_INTERNAL_ERROR
#define ACBLAS_STATUS_NOT_SUPPORTED HIPBLAS_STATUS_NOT_SUPPORTED

#if HIP_VERSION >= 60500000
#define ACBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F
#define ACBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define ACBLAS_COMPUTE_32F_FAST_16F HIPBLAS_COMPUTE_32F_FAST_16F
#define acblasComputeType_t hipblasComputeType_t
#define hggcDataType_t hipDataType
#else
#define ACBLAS_COMPUTE_16F HIPBLAS_R_16F
#define ACBLAS_COMPUTE_32F HIPBLAS_R_32F
#define ACBLAS_COMPUTE_32F_FAST_16F HIPBLAS_R_32F
#define acblasComputeType_t hipblasDatatype_t
#define hggcDataType_t hipblasDatatype_t
#endif // HIP_VERSION >= 6050000

#if !defined(__HIP_PLATFORM_AMD__)
#error "The HIP backend supports only AMD targets"
#endif // !defined(__HIP_PLATFORM_AMD__)

#define COMPATIBLE_ARCH 1300

#if defined(__gfx900__) || defined(__gfx906__) || defined(__gfx909__) || defined(__gfx90c__)
#define GCN5
#endif // defined(__gfx900__) || defined(__gfx906__) || defined(__gfx909__) || defined(__gfx90c__)

#if defined(__gfx803__)
#define GCN4
#endif // defined(__gfx803__)

#if defined(GCN5) || defined(GCN4)
#define GCN
#endif // defined(GCN5) || defined(GCN4)

#if defined(__gfx950__)
#define CDNA4
#endif // defined(__gfx950__)

#if defined(__gfx942__)
#define CDNA3
#endif // defined(__gfx942__)

#if defined(__gfx90a__)
#define CDNA2
#endif // defined(__gfx90a__)

#if defined(__gfx908__)
#define CDNA1
#endif // defined(__gfx908__)

#if defined(CDNA4) || defined(CDNA3) || defined(CDNA2) || defined(CDNA1)
#define CDNA // For the entire family
#endif // defined(CDNA4) || defined(CDNA3) || defined(CDNA2) || defined(CDNA1)

#if defined(__GFX12__)
#define RDNA4
#endif // defined(__GFX12__)

#if defined(__GFX11__)
#define RDNA3
#endif // defined(__GFX11__)

#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define RDNA3_5
#endif // defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)

#if defined(RDNA3) && !defined(RDNA3_5)
#define RDNA3_0
#endif // defined(RDNA3) && !defined(RDNA3_5)

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx1037__)
#define RDNA2
#endif

#if defined(__gfx1010__) || defined(__gfx1012__)
#define RDNA1
#endif // defined(__gfx1010__) || defined(__gfx1012__)

#if defined(RDNA4) || defined(RDNA3) || defined(RDNA2) || defined(RDNA1)
#define RDNA // For the entire family
#endif // defined(RDNA4) || defined(RDNA3) || defined(RDNA2) || defined(RDNA1)

#ifndef __has_builtin
    #define __has_builtin(x) 0
#endif

typedef __hip_bfloat16 ppu_bfloat16;
typedef __hip_bfloat162 ppu_bfloat162;

#if HIP_VERSION >= 60200000
#include <hip/hip_fp8.h>
typedef __hip_fp8_e4m3 __hg_fp8_e4m3;
#define FP8_AVAILABLE
#endif // HIP_VERSION >= 60200000

typedef int8_t int8x4_t __attribute__((ext_vector_type(4)));
typedef uint8_t uint8x4_t __attribute__((ext_vector_type(4)));
static __device__ __forceinline__ int __vsubss4(const int a, const int b) {
    const int8x4_t va = reinterpret_cast<const int8x4_t&>(a);
    const int8x4_t vb = reinterpret_cast<const int8x4_t&>(b);
#if __has_builtin(__builtin_elementwise_sub_sat)
    const int8x4_t c = __builtin_elementwise_sub_sat(va, vb);
    return reinterpret_cast<const int &>(c);
#else
    int8x4_t c;
    int16_t tmp;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        tmp = va[i] - vb[i];
        if(tmp > std::numeric_limits<int8_t>::max()) tmp = std::numeric_limits<int8_t>::max();
        if(tmp < std::numeric_limits<int8_t>::min()) tmp = std::numeric_limits<int8_t>::min();
        c[i] = tmp;
    }
    return reinterpret_cast<int &>(c);
#endif // __has_builtin(__builtin_elementwise_sub_sat)
}

static __device__ __forceinline__ int __vsub4(const int a, const int b) {
    return __vsubss4(a, b);
}

static __device__ __forceinline__ unsigned int __vcmpeq4(unsigned int a, unsigned int b) {
    const uint8x4_t& va = reinterpret_cast<const uint8x4_t&>(a);
    const uint8x4_t& vb = reinterpret_cast<const uint8x4_t&>(b);
    unsigned int c;
    uint8x4_t& vc = reinterpret_cast<uint8x4_t&>(c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vc[i] = va[i] == vb[i] ? 0xff : 0x00;
    }
    return c;
}

static __device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    const uint8x4_t& va = reinterpret_cast<const uint8x4_t&>(a);
    const uint8x4_t& vb = reinterpret_cast<const uint8x4_t&>(b);
    unsigned int c;
    uint8x4_t& vc = reinterpret_cast<uint8x4_t&>(c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vc[i] = va[i] == vb[i] ? 0x00 : 0xff;
    }
    return c;
}

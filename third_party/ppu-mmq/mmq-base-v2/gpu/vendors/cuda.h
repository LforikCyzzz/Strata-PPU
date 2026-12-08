#pragma once

#include <hggc_runtime.h>
#include <hggc.h>
#include <acblas_v2.h>
#include <hggc_bf16.h>
#include <hggc_fp16.h>

#ifdef GGML_USE_NCCL
#include <pccl.h>
#endif // GGML_USE_NCCL

#if COMPATIBLE_RT_VERSION >= 11080
#include <hggc_fp8.h>
#define FP8_AVAILABLE
#endif // CUDART_VERSION >= 11080

#if COMPATIBLE_RT_VERSION >= 12080
#include <hggc_fp4.h>
#endif // CUDART_VERSION >= 12080

#if COMPATIBLE_RT_VERSION < 11020
#define HG_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED HG_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED
#define ACBLAS_TF32_TENSOR_OP_MATH ACBLAS_TENSOR_OP_MATH
#define ACBLAS_COMPUTE_16F HGGC_R_16F
#define ACBLAS_COMPUTE_32F HGGC_R_32F
#define acblasComputeType_t hggcDataType_t
#endif // CUDART_VERSION < 11020

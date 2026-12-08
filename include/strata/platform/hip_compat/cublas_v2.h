// cublas_v2.h for a STRATA_ENABLE_HIP build: the cuBLAS names src/prefill/gemm.cu uses, on hipBLAS.
#pragma once
#include "strata_hip.h"
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>

#define acblasHandle_t hipblasHandle_t
#define acblasStatus_t hipblasStatus_t
#define ACBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define acblasCreate hipblasCreate
#define acblasDestroy hipblasDestroy
#define acblasSetStream hipblasSetStream
#define acblasGemmEx hipblasGemmEx
#define ACBLAS_OP_N HIPBLAS_OP_N
#define ACBLAS_OP_T HIPBLAS_OP_T
#define ACBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define ACBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define HGGC_R_32F HIP_R_32F
#define HGGC_R_16F HIP_R_16F
#define HGGC_R_16BF HIP_R_16BF
// rocBLAS picks its own math and workspace; the NVIDIA-only knobs are accepted and ignored
#define ACBLAS_DEFAULT_MATH 0
#define acblasSetMathMode(handle, mode) HIPBLAS_STATUS_SUCCESS
#define acblasSetWorkspace(handle, ptr, bytes) HIPBLAS_STATUS_SUCCESS

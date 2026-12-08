// src/prefill/mmq_nvfp4_w4a4.cu - NVFP4 MMQ with FP4 activations on Blackwell (W4A4, opt-in: STRATA_PREFILL_NVFP4=w4a4).
//
// RTX 50's FP4 MMA exists only in the arch-specific target (sm_120a), so this is the one translation unit CMake
// builds with 12x -> 12xa (strata_mmq_w4a4); everything else, the default NVFP4 path included, keeps the plain
// architectures and runs on every Blackwell card (sm_121 too). Here mmq.cuh's NVFP4 tile loader and quantize.cu's
// FP4 activation quantizer see BLACKWELL_MMA_AVAILABLE together - they must agree on the activations' layout.
// Their non-static symbols are renamed so they cannot fold with strata_mmq's plain-arch copies.
#include "common.cuh"
#include "strata/prefill/moe_mmq.hpp"

#define mul_mat_q_switch_J strata_w4a4_mul_mat_q_switch_J
#define mul_mat_q_case strata_w4a4_mul_mat_q_case
#define quantize_row_q8_1_cuda strata_w4a4_quantize_row_q8_1_cuda
#define quantize_mmq_q8_1_cuda strata_w4a4_quantize_mmq_q8_1_cuda
#define quantize_scatter_mmq_q8_1_cuda strata_w4a4_quantize_scatter_mmq_q8_1_cuda
#define quantize_scatter_mmq_fp4_cuda strata_w4a4_quantize_scatter_mmq_fp4_cuda
#define quantize_mmq_fp4_cuda strata_w4a4_quantize_mmq_fp4_cuda
#include "mmq.cuh"
#include "quantize.cu"

DECL_MMQ_CASE(GGML_TYPE_NVFP4);

namespace {
// 1 when this unit's device code has the FP4 MMA (built for the running card's 12xa); a card without an image
// here (an architecture not in the list, or sm_121 against a 120a build) fails the launch: W4A4 is then off
__global__ void w4a4_probe_kernel(int* out) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    *out = 1;
#else
    *out = 0;
#endif
}
}  // namespace

namespace strata::prefill::mmq {
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK) && defined(STRATA_PPU_W4A4_SOFT)
// The original FP4 activation pack and NVFP4 weight pack, evaluated without native FP4 MMA.
// One block per routed token/output row; scale application is identical to the original logical product.
__global__ void ppu_w4a4_soft_product(const uint8_t* weights,const block_fp4_mmq* xq,const float* scales,
 const int32_t* bounds,const int32_t* ids,float* dst,int64_t cols,int64_t outrows,int64_t total_rows,int64_t ld,size_t stride) {
 const int e=blockIdx.z, row=bounds[e]+blockIdx.y, o=blockIdx.x;
 if(row>=bounds[e+1])return;
 const block_nvfp4* wr=reinterpret_cast<const block_nvfp4*>(weights+size_t(e)*stride)+size_t(o)*(cols/QK_NVFP4);
 float sum=0.f;
 for(int64_t k=threadIdx.x;k<cols;k+=blockDim.x){
   const int wi=k%QK_NVFP4, ws=wi/QK_NVFP4_SUB, wj=wi%QK_NVFP4_SUB;
   const uint8_t wb=wr[k/QK_NVFP4].qs[ws*8+wj%8];
   const unsigned wc=wj<8?wb&15:wb>>4;
   const block_fp4_mmq& xb=xq[(k/QK_FP4_MMQ)*total_rows+row];
   const int xi=k%QK_FP4_MMQ,xs=xi/QK_NVFP4_SUB,xj=xi%QK_NVFP4_SUB;
   const uint8_t ab=reinterpret_cast<const uint8_t*>(xb.qs)[xs*8+xj%8];
   const unsigned ac=xj<8?ab&15:ab>>4;
   const float wv=float(kvalues_fp4[wc])*ggml_cuda_ue4m3_to_fp32(wr[k/QK_NVFP4].d[ws]);
   const float av=float(kvalues_fp4[ac])*ggml_cuda_ue4m3_to_fp32(reinterpret_cast<const uint8_t*>(xb.d4)[xs]);
   sum=fmaf(wv,av,sum);
 }
 __shared__ float v[128];v[threadIdx.x]=sum;__syncthreads();
 for(int n=64;n;n/=2){if(threadIdx.x<n)v[threadIdx.x]+=v[threadIdx.x+n];__syncthreads();}
 if(threadIdx.x==0)dst[size_t(ids?ids[row]:row)*ld+o]=v[0]*scales[row];
}
void run_nvfp4_w4a4_soft(const Product& p,hggcStream_t s) {
 ppu_w4a4_soft_product<<<dim3(p.w_rows,p.max_rows,p.n),128,0,s>>>(static_cast<const uint8_t*>(p.w),static_cast<const block_fp4_mmq*>(p.xq),p.y_scale,p.bounds,p.ids,p.dst,p.w_cols,p.w_rows,p.total_rows,p.ld_dst,p.expert_bytes);
}
#endif
bool w4a4_available() {
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK) && defined(STRATA_PPU_W4A4_SOFT)
    return true;
#endif
    int* d = nullptr;
    int h = 0;
    if (hggcMalloc(&d, sizeof(int)) != hggcSuccess) { (void) hggcGetLastError(); return false; }
    w4a4_probe_kernel<<<1, 1>>>(d);
    const bool ran = hggcGetLastError() == hggcSuccess && hggcMemcpy(&h, d, sizeof(int), hggcMemcpyDeviceToHost) == hggcSuccess;
    (void) hggcGetLastError();
    hggcFree(d);
    return ran && h == 1;
}
void run_nvfp4_w4a4(ggml_backend_cuda_context& ctx, const mmq_args& a, hggcStream_t s) {
    strata_w4a4_mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, a, s);
}
void quantize_nvfp4_w4a4(const float* x, const int32_t* ids, void* xq, float* yscale, bool aligned, int64_t cols,
                         int64_t ld, int64_t rows, int64_t padded, hggcStream_t s) {
    strata_w4a4_quantize_mmq_fp4_cuda(x, ids, xq, yscale, GGML_TYPE_NVFP4, aligned, cols, ld, rows * ld, rows * ld,
                                      padded, rows, 1, 1, s);
}
}  // namespace strata::prefill::mmq

#include "strata/kernels/iq3s_prefill.hpp"

#include <hggc_fp16.h>
#include <hggc_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace strata::kernels {
namespace {

// Each warp owns one gate/up output channel and reuses the decoded weights across its token rows.
template <int Rows>
__global__ void project_gate_up(const block_iq3_s* gate, const block_iq3_s* up,
                                const __half* x, int channels, int n_embd, float* out) {
    constexpr int warp = 32;
    const int output_row = blockIdx.x * (blockDim.x / warp) + threadIdx.x / warp;
    if (output_row >= channels) return;
    const int lane = threadIdx.x % warp;
    const int group = lane % 8, inner = lane / 8;
    const int first = 32 * group + 8 * inner;
    const int blocks_per_row = n_embd / QK_K;
    const auto* weight = (output_row % 2 ? up : gate) + (output_row / 2) * blocks_per_row;
    float sums[Rows]{};

    for (int b = 0; b < blocks_per_row; ++b) {
        const auto& block = weight[b];
        const uint8_t* qs = block.qs + 8 * group;
        const uint32_t grid0 = iq3s_grid[qs[2 * inner] | ((block.qh[group] << (8 - 2 * inner)) & 256)];
        const uint32_t grid1 = iq3s_grid[qs[2 * inner + 1] | ((block.qh[group] << (7 - 2 * inner)) & 256)];
        const float scale = __half2float(block.d) * (1 + 2 * ((block.scales[group / 2] >> (4 * (group % 2))) & 15));
        const uint8_t signs = block.signs[4 * group + inner];
        const int offset = b * QK_K + first;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t packed = j < 4 ? grid0 : grid1;
            const float magnitude = float((packed >> (8 * (j % 4))) & 255u);
            const float w = __half2float(__float2half(scale * magnitude * (signs & (1u << j) ? -1.0f : 1.0f)));
#pragma unroll
            for (int row = 0; row < Rows; ++row)
                sums[row] = fmaf(w, __half2float(x[row * n_embd + offset + j]), sums[row]);
        }
    }
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        for (int shift = 16; shift > 0; shift >>= 1)
            sums[row] += __shfl_down_sync(0xffffffffu, sums[row], shift);
        if (lane == 0) out[row * channels + output_row] = sums[row];
    }
}

template <int Rows>
__global__ void project_down(const block_iq4_nl* weights, const __half* x,
                             int n_ff, int n_embd, float* out) {
    constexpr int warp = QK4_NL;
    const int channel = blockIdx.x * (blockDim.x / warp) + threadIdx.x / warp;
    if (channel >= n_embd) return;
    const int lane = threadIdx.x % warp;
    const int blocks_per_channel = n_ff / QK4_NL;
    const auto* weight = weights + channel * blocks_per_channel;
    float sums[Rows]{};

    for (int b = 0; b < blocks_per_channel; ++b) {
        const auto& block = weight[b];
        const uint8_t packed = block.qs[lane % 16];
        const uint8_t value = lane < 16 ? packed & 15u : packed >> 4;
        const float scale = __half2float(block.d);
        const float w = __half2float(__float2half(scale * kvalues_iq4nl[value]));
        const int offset = b * QK4_NL + lane;
#pragma unroll
        for (int row = 0; row < Rows; ++row)
            sums[row] = fmaf(w, __half2float(x[row * n_ff + offset]), sums[row]);
    }
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        for (int shift = 16; shift > 0; shift >>= 1)
            sums[row] += __shfl_down_sync(0xffffffffu, sums[row], shift);
        if (lane == 0) out[row * n_embd + channel] = sums[row];
    }
}

}  // namespace

bool iq3s_prefill_gate_up(const void* gate, const void* up, const uint16_t* x,
                          int rows, int n_ff, int n_embd, float* out, void* stream) {
    if (rows < 1 || rows > 4 || n_ff <= 0 || n_embd <= 0 || n_embd % QK_K != 0) return false;
    constexpr int threads = 128;
    const int channels = 2 * n_ff;
    const int blocks = (channels + 3) / 4;
    const auto* g = static_cast<const block_iq3_s*>(gate);
    const auto* u = static_cast<const block_iq3_s*>(up);
    const auto* activation = reinterpret_cast<const __half*>(x);
    auto s = static_cast<hggcStream_t>(stream);
    switch (rows) {
        case 1: project_gate_up<1><<<blocks, threads, 0, s>>>(g, u, activation, channels, n_embd, out); break;
        case 2: project_gate_up<2><<<blocks, threads, 0, s>>>(g, u, activation, channels, n_embd, out); break;
        case 3: project_gate_up<3><<<blocks, threads, 0, s>>>(g, u, activation, channels, n_embd, out); break;
        case 4: project_gate_up<4><<<blocks, threads, 0, s>>>(g, u, activation, channels, n_embd, out); break;
    }
    return hggcGetLastError() == hggcSuccess;
}

bool iq4nl_prefill_down(const void* weights, const uint16_t* x, int rows,
                         int n_ff, int n_embd, float* out, void* stream) {
    if (rows < 1 || rows > 4 || n_embd <= 0 || n_ff <= 0 || n_ff % QK4_NL != 0) return false;
    constexpr int threads = 128;
    const int blocks = (n_embd + 3) / 4;
    const auto* quantized = static_cast<const block_iq4_nl*>(weights);
    const auto* activation = reinterpret_cast<const __half*>(x);
    auto s = static_cast<hggcStream_t>(stream);
    switch (rows) {
        case 1: project_down<1><<<blocks, threads, 0, s>>>(quantized, activation, n_ff, n_embd, out); break;
        case 2: project_down<2><<<blocks, threads, 0, s>>>(quantized, activation, n_ff, n_embd, out); break;
        case 3: project_down<3><<<blocks, threads, 0, s>>>(quantized, activation, n_ff, n_embd, out); break;
        case 4: project_down<4><<<blocks, threads, 0, s>>>(quantized, activation, n_ff, n_embd, out); break;
    }
    return hggcGetLastError() == hggcSuccess;
}

}  // namespace strata::kernels

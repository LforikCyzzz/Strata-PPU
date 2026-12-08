#pragma once

#include <cstdint>

namespace strata::kernels {

// IQ3_S gate/up projection with FP16 inputs and FP32 output. Returns false for unsupported geometry.
bool iq3s_prefill_gate_up(const void* gate, const void* up, const uint16_t* x,
                          int rows, int n_ff, int n_embd, float* out, void* stream);

// IQ4_NL down projection for the same expert pack, with FP16 inputs and FP32 output.
bool iq4nl_prefill_down(const void* weights, const uint16_t* x, int rows,
                         int n_ff, int n_embd, float* out, void* stream);

}  // namespace strata::kernels

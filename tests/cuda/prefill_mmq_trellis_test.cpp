// prefill_mmq_kquant_test - the prompt path's MMQ products for the expert formats of Unsloth's UD-Q4_K_XL and
// UD-Q6_K_XL (gate/up Q4_K / Q5_K / Q6_K at 1280 x 2560, down Q5_1 and Q8_0 at 2560 x 640), on synthetic weights
// quantized by ggml's own
// reference quantizers, against a double-precision product of ggml's dequantized weights.  MMQ rounds the activations
// to q8_1 by design, so this is a screen for layout, stride, expert-bound and row-id errors (the bounds of
// tests/hip/prefill_mmq_parity.cpp), not a bit-exactness test.  Several experts per product, permuted rows, an
// all-zero row.  The MMQ path covers gate/up Q4_K / Q5_K / Q6_K and down Q5_1 / Q8_0 (UD-Q4_K_XL / UD-Q6_K_XL).
#include "strata/prefill/moe_mmq.hpp"

#include "ggml.h"
#include "tq_states.hpp"
#include "tq_lut_i8_host.hpp"

#include <hggc_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mmq = strata::prefill::mmq;

void ck(hggcError_t e, const char* what) {
    if (e != hggcSuccess) throw std::runtime_error(std::string(what) + ": " + hggcGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(hggcMalloc(&p, n), "hggcMalloc"); }
    ~Dev() { hggcFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

namespace tq = strata::kernels::cpu::tq_detail;
bool is_trellis(ggml_type t) { return int(t)>=144 && int(t)<=146; }
int tq_k(ggml_type t) { return int(t)==144?8:int(t)==145?6:7; }
size_t row_bytes(ggml_type t,int64_t cols) { return is_trellis(t)?size_t(cols/128)*(2+4*tq_k(t)):ggml_row_size(t,cols); }
void tq_decode(ggml_type t,const uint8_t* p,float* w,int64_t cols) {
 const int k=tq_k(t); for(int64_t b=0;b<cols/128;b++,p+=2+4*k) {
  uint32_t st[32]; if(k==8)tq::tq_states<8>(p+2,st);else if(k==6)tq::tq_states<6>(p+2,st);else tq::tq_states<7>(p+2,st);
  const float scale=tq::tq_half_to_float(tq::tq_ld16(p))*TQ_LUT_I8_SCALE;
  for(int j=0;j<32;j++){uint32_t h=st[j]*0x9e3779b1u;uint16_t a=tq_lut_i8[h>>21],c=tq_lut_i8[(h>>10)&2047u];w[b*128+j*4]=scale*int8_t(a&255);w[b*128+j*4+1]=scale*int8_t(a>>8);w[b*128+j*4+2]=scale*int8_t(c&255);w[b*128+j*4+3]=scale*int8_t(c>>8);}
 }
}
std::vector<uint8_t> make_matrix(ggml_type t, int64_t rows, int64_t cols, int expert, int trial) {
    if(is_trellis(t)) { std::vector<uint8_t> out(size_t(rows)*row_bytes(t,cols));std::mt19937 rng(20261130u+257u*trial+expert);for(auto& x:out)x=uint8_t(rng());for(size_t j=0;j<out.size();j+=2+4*tq_k(t)){uint16_t d=uint16_t(0x1800u+(rng()&0x7ffu));std::memcpy(out.data()+j,&d,2);}return out; }
    const auto* tr = ggml_get_type_traits(t);
    const size_t rb = row_bytes(t, cols);
    std::vector<uint8_t> out((size_t) rows * rb);
    if (t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
        t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS) {
        if (!tr || !tr->to_float) throw std::runtime_error("no IQ reference dequantizer");
        std::mt19937 rng(20261130u + 257u * trial + expert);
        for (auto& byte : out) byte = static_cast<uint8_t>(rng());
        for (size_t i = 0; i < out.size(); i += ggml_type_size(t)) {
            // Both formats start each block with a finite FP16 scale.
            const uint16_t scale = static_cast<uint16_t>(0x1800u + (rng() & 0x7ffu));
            std::memcpy(out.data() + i, &scale, sizeof(scale));
        }
        return out;
    }
    if (tr == nullptr || tr->from_float_ref == nullptr) throw std::runtime_error("no reference quantizer");
    std::vector<float> row((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t k = 0; k < cols; ++k) {
            const int code = (int) ((k * 37 + r * 19 + expert * 23 + trial * 11) % 101) - 50;
            row[(size_t) k] = 0.025f * std::sin(0.013f * (float) (k + 1) + 0.17f * (float) r + 0.31f * (float) expert) +
                              0.0015f * (float) code;
        }
        tr->from_float_ref(row.data(), out.data() + (size_t) r * rb, cols);
    }
    return out;
}

std::vector<float> make_x(int rows, int64_t cols, int trial) {
    std::vector<float> x((size_t) rows * (size_t) cols);
    for (int r = 0; r < rows; ++r)
        for (int64_t k = 0; k < cols; ++k)
            x[(size_t) r * (size_t) cols + (size_t) k] =
                0.45f * std::sin(0.009f * (float) (k + 1) + 0.23f * (float) r + 0.07f * (float) trial) +
                0.17f * std::cos(0.021f * (float) (k + 3) - 0.19f * (float) r) +
                0.002f * (float) (((k * 7 + r * 13 + trial * 5) % 19) - 9);
    std::fill(x.end() - cols, x.end(), 0.0f);   // an all-zero row: exactly zero out
    return x;
}

std::vector<int32_t> perm(int n, int shift, bool reverse) {
    std::vector<int32_t> p((size_t) n);
    for (int i = 0; i < n; ++i) p[(size_t) i] = (int32_t) (((reverse ? n - 1 - i : i) + shift) % n);
    return p;
}

// one grouped product: experts side by side at one stride (a zeroed tail after them, as prefill.cpp stages them)
void product(mmq::Context& ctx, hggcStream_t s, const char* name, ggml_type t, int64_t out_rows, int64_t cols,
             const std::vector<int>& counts, int trial) {
    if (!mmq::supported((int) t)) throw std::runtime_error(std::string(name) + ": not covered by this build");
    const int n = (int) counts.size(), rows = std::accumulate(counts.begin(), counts.end(), 0);
    std::vector<int32_t> bounds((size_t) n + 1, 0);
    for (int e = 0; e < n; ++e) bounds[(size_t) e + 1] = bounds[(size_t) e] + counts[(size_t) e];
    const auto src = perm(rows, trial + 1, false), dst = perm(rows, trial + 2, true);
    const std::vector<float> x = make_x(rows, cols, trial);
    const size_t eb = mmq::matrix_bytes((int) t, out_rows, cols);
    if (eb != (size_t) out_rows * row_bytes(t, cols)) throw std::runtime_error(std::string(name) + ": matrix_bytes");
    std::vector<std::vector<uint8_t>> ws;
    std::vector<uint8_t> w((size_t) n * eb + 4096, 0);
    for (int e = 0; e < n; ++e) {
        ws.push_back(make_matrix(t, out_rows, cols, e, trial));
        std::copy(ws.back().begin(), ws.back().end(), w.begin() + (ptrdiff_t) ((size_t) e * eb));
    }
    Dev dx(x.size() * 4), dsrc((size_t) rows * 4), ddst((size_t) rows * 4), db(bounds.size() * 4), dw(w.size()),
        dxq(mmq::q8_bytes(rows, cols)), dy((size_t) rows * (size_t) out_rows * 4);
    ck(hggcMemcpy(dx.p, x.data(), x.size() * 4, hggcMemcpyHostToDevice), "x");
    ck(hggcMemcpy(dsrc.p, src.data(), src.size() * 4, hggcMemcpyHostToDevice), "src");
    ck(hggcMemcpy(ddst.p, dst.data(), dst.size() * 4, hggcMemcpyHostToDevice), "dst");
    ck(hggcMemcpy(db.p, bounds.data(), bounds.size() * 4, hggcMemcpyHostToDevice), "bounds");
    ck(hggcMemcpy(dw.p, w.data(), w.size(), hggcMemcpyHostToDevice), "w");
    ck(hggcMemset(dy.p, 0xff, (size_t) rows * (size_t) out_rows * 4), "sentinel");
    // the copies and the sentinel above run on the legacy stream, which a non-blocking stream does not wait for: a
    // pageable cudaMemcpy/cudaMemset can still be in flight when the kernels start (a 128-SM 4090 caught it)
    ck(hggcDeviceSynchronize(), "inputs");
    mmq::quantize((const float*) dx.p, (const int32_t*) dsrc.p, dxq.p, (int) t, cols, cols, rows, s);
    mmq::Product p;
    p.w = dw.p; p.type = (int) t; p.w_rows = out_rows; p.w_cols = cols; p.expert_bytes = eb; p.n = n;
    p.xq = dxq.p; p.bounds = (const int32_t*) db.p; p.ids = (const int32_t*) ddst.p; p.total_rows = rows;
    p.max_rows = *std::max_element(counts.begin(), counts.end()); p.dst = (float*) dy.p; p.ld_dst = out_rows;
    ctx.run(p, s);
    ck(hggcGetLastError(), "launch");
    ck(hggcStreamSynchronize(s), "sync");
    std::vector<float> got((size_t) rows * (size_t) out_rows);
    ck(hggcMemcpy(got.data(), dy.p, got.size() * 4, hggcMemcpyDeviceToHost), "y");

    const auto* tr = is_trellis(t)?nullptr:ggml_get_type_traits(t);
    std::vector<float> ref(got.size(), 0.0f), wd((size_t) out_rows * (size_t) cols);
    for (int e = 0; e < n; ++e) {
        const size_t rb = row_bytes(t, cols);
        for (int64_t o = 0; o < out_rows; ++o) {
            const auto* p=ws[(size_t)e].data()+size_t(o)*rb;auto* q=wd.data()+size_t(o)*size_t(cols);if(is_trellis(t))tq_decode(t,p,q,cols);else tr->to_float(p,q,cols);
        }
        for (int r = bounds[(size_t) e]; r < bounds[(size_t) e + 1]; ++r) {
            const float* xr = x.data() + (size_t) src[(size_t) r] * (size_t) cols;
            for (int64_t o = 0; o < out_rows; ++o) {
                double acc = 0;
                const float* wr = wd.data() + (size_t) o * (size_t) cols;
                for (int64_t k = 0; k < cols; ++k) acc += (double) wr[k] * xr[k];
                ref[(size_t) dst[(size_t) r] * (size_t) out_rows + (size_t) o] = (float) acc;
            }
        }
    }
    double err2 = 0, ref2 = 0, max_abs = 0, zero_max = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) throw std::runtime_error(std::string(name) + ": unwritten or non-finite output");
        const double d = (double) got[i] - ref[i];
        err2 += d * d; ref2 += (double) ref[i] * ref[i]; max_abs = std::max(max_abs, std::fabs(d));
    }
    for (int r = 0; r < rows; ++r)
        if (src[(size_t) r] == rows - 1)   // the zero row
            for (int64_t o = 0; o < out_rows; ++o)
                zero_max = std::max(zero_max, (double) std::fabs(got[(size_t) dst[(size_t) r] * (size_t) out_rows + (size_t) o]));
    const double rms = std::sqrt(ref2 / (double) ref.size()), rel = std::sqrt(err2 / (double) ref.size()) / rms;
    std::printf("%-22s rows %2d experts %d  ref_rms %.4g  rel_l2 %.5f  max/rms %.4f  zero row %.3g\n", name, rows, n, rms,
                rel, max_abs / rms, zero_max);
    if (rel > 0.04 || max_abs / rms > 0.35 || zero_max > std::max(1e-5, 1e-4 * rms))
        throw std::runtime_error(std::string(name) + ": outside the screen");
    if (std::getenv("STRATA_MMQ_PARITY_TIMING")) {
        hggcEvent_t start = nullptr, stop = nullptr;
        ck(hggcEventCreate(&start), "create start event");
        ck(hggcEventCreate(&stop), "create stop event");
        constexpr int repetitions = 50;
        std::array<float, 5> elapsed{};
        for (float& ms : elapsed) {
            ck(hggcEventRecord(start, s), "begin timing");
            for (int i = 0; i < repetitions; ++i) ctx.run(p, s);
            ck(hggcEventRecord(stop, s), "end timing");
            ck(hggcEventSynchronize(stop), "finish timing");
            ck(hggcEventElapsedTime(&ms, start, stop), "read timing");
        }
        std::sort(elapsed.begin(), elapsed.end());
        std::printf("MMQ timing %s rows %d max_rows %d experts %d median_us %.2f\n",
                    name, rows, p.max_rows, n, elapsed[2] * 1000 / repetitions);
        ck(hggcEventDestroy(stop), "destroy stop event");
        ck(hggcEventDestroy(start), "destroy start event");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool iq = argc == 2 && std::strcmp(argv[1], "--iq") == 0;
        const bool all_iq = argc == 2 && std::strcmp(argv[1], "--all-iq") == 0;
        const bool trellis = argc==2 && std::strcmp(argv[1], "--trellis")==0;
        const bool q50 = argc == 2 && std::strcmp(argv[1], "--q5-0") == 0;
        if (argc != 1 && !iq && !all_iq && !q50 && !trellis) throw std::runtime_error("expected --iq, --all-iq, --q5-0 or no arguments");
        if (!mmq::built()) { std::printf("no MMQ in this build\n"); return 1; }
        hggcStream_t s = nullptr;
        ck(hggcStreamCreateWithFlags(&s, hggcStreamNonBlocking), "stream");
        {
            mmq::Context ctx;
            std::vector<std::vector<int>> batches{{1, 3, 3}, {4, 1, 2}, {2, 3}, {17}};
            if (iq) batches.push_back({2, 0, 15, 27, 3, 7, 0, 20, 33, 5, 10, 1, 16, 32, 8, 4});
            if (iq && std::getenv("STRATA_MMQ_PARITY_TIMING"))
                batches.push_back({1, 0, 6, 3, 8, 2, 14, 4, 28, 71, 9, 2, 14, 7, 36, 82});
            int trial = 0;
            for (const auto& counts : batches) {
                const std::string tag = "-" + std::to_string(trial);
                if(trellis) {for(int t=144;t<=146;t++)product(ctx,s,("trellis-"+std::to_string(t)+tag).c_str(),ggml_type(t),1280,2560,counts,trial);++trial;continue;}
                if (all_iq) {
                    for (ggml_type t : {GGML_TYPE_Q2_0, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0})
                        product(ctx, s, (std::string(ggml_type_name(t)) + tag).c_str(), t, 1280, 2560, counts, trial);
                    ++trial; continue;
                }
                if (q50) {
                    product(ctx, s, ("Q5_0 gate/up" + tag).c_str(), GGML_TYPE_Q5_0, 1280, 2560, counts, trial);
                    ++trial; continue;
                }
                if (iq) {
                    product(ctx, s, ("IQ3_S gate/up" + tag).c_str(), GGML_TYPE_IQ3_S, 1280, 2560, counts, trial);
                    product(ctx, s, ("IQ4_NL down" + tag).c_str(), GGML_TYPE_IQ4_NL, 2560, 640, counts, trial + 5);
                    ++trial;
                    continue;
                }
                product(ctx, s, ("Q4_K gate/up" + tag).c_str(), GGML_TYPE_Q4_K, 1280, 2560, counts, trial);
                product(ctx, s, ("Q5_K gate/up" + tag).c_str(), GGML_TYPE_Q5_K, 1280, 2560, counts, trial + 5);
                product(ctx, s, ("Q6_K gate/up" + tag).c_str(), GGML_TYPE_Q6_K, 1280, 2560, counts, trial + 17);
                product(ctx, s, ("Q5_1 down" + tag).c_str(), GGML_TYPE_Q5_1, 2560, 640, counts, trial + 9);
                product(ctx, s, ("Q8_0 down" + tag).c_str(), GGML_TYPE_Q8_0, 2560, 640, counts, trial + 13);
                ++trial;
            }
        }
        ck(hggcStreamDestroy(s), "destroy");
        std::printf("prefill MMQ %s screen passed\n", iq ? "IQ" : "K-quant");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prefill MMQ screen failed: %s\n", e.what());
        return 1;
    }
}

// src/kernels/pdl_parity.cpp - programmatic dependent launch (pdl.hpp) in a captured graph, tested bitwise.
//
//     build/pdl_parity [--replays N]
//
// WHAT IT CHECKS.  A chain shaped like the verify window's - quantize, multi-column MMVQ (a small-K and a large-K
// format), BF16 multi-row GEMV, the shared Q8_1 buffer rewritten by the next quantization, a memcpy node, a fork onto a
// second stream and a join - is captured twice: with pdl_scope() off (ordinary launches) and on.  Then:
//   1. every output of the PDL graph is bitwise the ordinary graph's, over many replays; before each replay every
//      intermediate is overwritten with NaN bytes, so a kernel that read its input before the kernel writing it had
//      finished would see NaNs and fail;
//   2. every programmatic edge of the PDL graph joins two kernel nodes, and every node with a programmatic in-edge
//      has kernels only before it (the kernel after the memcpy must be an ordinary launch); with STRATA_DF_PDL=2 also
//      no programmatic edge into a node with a second in-edge (the kernel after the join);
//   3. power: where pdl_supported() (sm_90+ with code built for it) the PDL graph has programmatic edges, elsewhere
//      it has none.
// Also copy_rows_strided against the cudaMemcpy2DAsync it replaces in the verify window.  GPU, synthetic, no model.
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <hggc_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(hggcError_t e, const char* what) {
    if (e != hggcSuccess) {
        std::printf("CUDA: %s: %s\n", what, hggcGetErrorString(e));
        std::exit(2);
    }
}

// The set-up fills and copies run on the legacy default stream, which does not order the non-blocking streams the
// kernels run on, and may return before the device has finished them: each one is completed before it is used.
template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(hggcMalloc(&p, n * sizeof(T)), "malloc");
    ck(hggcMemset(p, 0, n * sizeof(T)), "memset");
    ck(hggcDeviceSynchronize(), "memset sync");
    return p;
}

// a normal fp16 in +-[2^-10, 2^-5) (mmvq_multi_parity's: finite scales keep every output finite)
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

// random quantized weights with sane fp16 scales at byte 0 of each block (Q8_0: 34 bytes, IQ4_XS: 136 bytes)
void* quant_weights(int type, int n_in, int n_out, int block_elems, int block_bytes, std::mt19937& rng) {
    const size_t bytes = k::native_mmvq_weight_bytes(type, n_in, n_out);
    std::vector<uint8_t> w(bytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    const size_t blocks = (size_t) n_out * (size_t) (n_in / block_elems);
    if (blocks * (size_t) block_bytes != bytes) {
        std::printf("type %d: %zu blocks of %d bytes are not the %zu weight bytes\n", type, blocks, block_bytes, bytes);
        std::exit(2);
    }
    for (size_t i = 0; i < blocks; ++i) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[i * (size_t) block_bytes], &h, 2);
    }
    void* d = nullptr;
    ck(hggcMalloc(&d, bytes), "malloc w");
    ck(hggcMemcpy(d, w.data(), bytes, hggcMemcpyHostToDevice), "copy w");
    ck(hggcDeviceSynchronize(), "copy w sync");
    return d;
}

uint16_t* bf16_weights(int n_in, int n_out, float scale, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<uint16_t> w((size_t) n_in * n_out);
    for (auto& v : w) v = k::bf16_from_f32(nd(rng));
    uint16_t* d = dalloc<uint16_t>(w.size());
    ck(hggcMemcpy(d, w.data(), w.size() * 2, hggcMemcpyHostToDevice), "copy bf16 w");
    ck(hggcDeviceSynchronize(), "copy bf16 w sync");
    return d;
}

constexpr int T = 4, N = 2560, NB = 6144;   // a window of 4 tokens, n_embd, a wide projection

struct Bufs {
    float *x0, *y1, *y2, *y3, *y4, *y5, *y5c, *y6, *y7, *y8;
    uint8_t *q, *q2;
    unsigned long long* stamps;
};

// The chain (one capture).  `side`/`ev*`: the fork and join, as the verify window's branches make them.
void record(const Bufs& b, void* w_q8, void* w_iq4, uint16_t* w_b1, uint16_t* w_b2, hggcStream_t s, hggcStream_t side,
            hggcEvent_t ev_fork, hggcEvent_t ev_join) {
    k::native_quantize_q8_1(b.x0, b.q, N, T, s);                          // A
    k::native_mmvq(8, w_q8, b.q, b.y1, N, N, T, s);                       // B  Q8_0, large K
    k::gpu_stamp(b.stamps, 0, s);
    k::native_quantize_q8_1(b.y1, b.q, N, T, s);                          // C  rewrites the q B read
    k::native_mmvq(23, w_iq4, b.q, b.y2, N, NB, T, s);                    // D  IQ4_XS, small K
    k::gpu_stamp(b.stamps, 1, s);
    k::bf16_gemv_fp32_mmvf_multi(b.y2, NB, w_b1, b.y3, N, NB, N, T, s);  // E
    ck(hggcMemcpyAsync(b.y4, b.y3, (size_t) T * N * 4, hggcMemcpyDeviceToDevice, s), "memcpy node");   // F
    k::native_quantize_q8_1(b.y4, b.q, N, T, s);                          // G  after a memcpy: ordinary
    k::native_mmvq(8, w_q8, b.q, b.y5, N, N, T, s);                       // H
    ck(hggcEventRecord(ev_fork, s), "fork");
    ck(hggcStreamWaitEvent(side, ev_fork, 0), "fork wait");
    k::copy_rows_strided(b.y5c, b.y5, T, N, N, side);                     // side: an ordinary kernel after H
    k::native_quantize_q8_1(b.y5c, b.q2, N, T, side);
    k::native_mmvq(8, w_q8, b.q2, b.y6, N, N, T, side);
    k::bf16_gemv_fp32_mmvf_multi(b.y5, N, w_b2, b.y7, N, N, N, T, s);    // main: beside the side branch
    ck(hggcEventRecord(ev_join, side), "join");
    ck(hggcStreamWaitEvent(s, ev_join, 0), "join wait");
    k::bf16_gemv_fp32_mmvf_multi(b.y6, N, w_b2, b.y8, N, N, N, T, s);    // after the join: ordinary
}

hggcGraphExec_t capture(bool pdl, const Bufs& b, void* w_q8, void* w_iq4, uint16_t* w_b1, uint16_t* w_b2,
                        hggcStream_t s, hggcStream_t side, hggcEvent_t ef, hggcEvent_t ej, size_t& prog, size_t& bad,
                        size_t& multi, size_t& mixed, void*& control) {
    k::pdl_scope() = pdl;
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    if(pdl) control=k::ppu_device_pdl_alloc();
#endif
    ck(hggcStreamBeginCapture(s, hggcStreamCaptureModeThreadLocal), "begin capture");
 #if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    k::ppu_device_pdl_reset(control,s);
 #endif
    record(b, w_q8, w_iq4, w_b1, w_b2, s, side, ef, ej);
    hggcGraph_t g = nullptr;
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    k::ppu_device_pdl_join(s);
#endif
    ck(hggcStreamEndCapture(s, &g), "end capture");
    k::pdl_scope() = false;
    prog = bad = multi = mixed = 0;
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    size_t device_waits=k::ppu_device_pdl_end();
#endif
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    size_t n = 0;
    ck(hggcGraphGetNodes(g, nullptr, &n), "PPU graph nodes");
    std::vector<hggcGraphNode_t> nodes(n);
    ck(hggcGraphGetNodes(g, nodes.data(), &n), "PPU graph nodes");
    size_t frees = 0;
    for (auto node : nodes) {
        hggcGraphNodeType type;
        ck(hggcGraphNodeGetType(node, &type), "PPU graph node type");
        if (type == hggcGraphNodeTypeMemAlloc) ++prog;
        if (type == hggcGraphNodeTypeMemFree) ++frees;
    }
    bad = prog == frees ? 0 : 1;
    if(control) { prog=device_waits; std::printf("Device-signalled graph waits: %zu\n",prog); }
#elif COMPATIBLE_RT_VERSION >= 12030
    size_t ne = 0;
#if COMPATIBLE_RT_VERSION >= 13000
    ck(hggcGraphGetEdges(g, nullptr, nullptr, nullptr, &ne), "edges");
#else
    ck(hggcGraphGetEdges_v2(g, nullptr, nullptr, nullptr, &ne), "edges");
#endif
    std::vector<hggcGraphNode_t> from(ne), to(ne);
    std::vector<hggcGraphEdgeData> ed(ne);
#if COMPATIBLE_RT_VERSION >= 13000
    ck(hggcGraphGetEdges(g, from.data(), to.data(), ed.data(), &ne), "edges");
#else
    ck(hggcGraphGetEdges_v2(g, from.data(), to.data(), ed.data(), &ne), "edges");
#endif
    std::map<hggcGraphNode_t, int> in_edges, prog_in, nonkernel_in;
    for (size_t i = 0; i < ne; ++i) {
        ++in_edges[to[i]];
        hggcGraphNodeType ta;
        ck(hggcGraphNodeGetType(from[i], &ta), "node type");
        if (ta != hggcGraphNodeTypeKernel) ++nonkernel_in[to[i]];
        if (ed[i].type == hggcGraphDependencyTypeProgrammatic) ++prog_in[to[i]];
    }
    for (size_t i = 0; i < ne; ++i) {
        if (ed[i].type != hggcGraphDependencyTypeProgrammatic) continue;
        ++prog;
        hggcGraphNodeType ta, tb;
        ck(hggcGraphNodeGetType(from[i], &ta), "node type");
        ck(hggcGraphNodeGetType(to[i], &tb), "node type");
        if (ta != hggcGraphNodeTypeKernel || tb != hggcGraphNodeTypeKernel) ++bad;
        if (in_edges[to[i]] != 1) ++multi;
    }
    for (const auto& kv : prog_in)
        if (nonkernel_in[kv.first] != 0) ++mixed;
#endif
    hggcGraphExec_t ex = nullptr;
    ck(hggcGraphInstantiate(&ex, g, 0), "instantiate");
    ck(hggcGraphDestroy(g), "destroy graph");
    return ex;
}

std::vector<uint32_t> read(const float* d, size_t n) {
    std::vector<uint32_t> h(n);
    ck(hggcMemcpy(h.data(), d, n * 4, hggcMemcpyDeviceToHost), "read");
    return h;
}

void copy_rows_strided_check(hggcStream_t s) {
    const int64_t rows = 3 * 32, w = 256, src_w = 512;   // a 3-token window's q heads: query half of each q/gate pair
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> src((size_t) rows * src_w);
    for (auto& v : src) v = nd(rng);
    float* ds = dalloc<float>(src.size());
    float* da = dalloc<float>((size_t) rows * w);
    float* db = dalloc<float>((size_t) rows * w);
    ck(hggcMemcpy(ds, src.data(), src.size() * 4, hggcMemcpyHostToDevice), "copy src");
    ck(hggcDeviceSynchronize(), "copy src sync");
    k::copy_rows_strided(da, ds, rows, w, src_w, s);
    ck(hggcMemcpy2DAsync(db, (size_t) w * 4, ds, (size_t) src_w * 4, (size_t) w * 4, (size_t) rows,
                         hggcMemcpyDeviceToDevice, s), "memcpy2d");
    ck(hggcStreamSynchronize(s), "sync");
    const auto a = read(da, (size_t) rows * w), b = read(db, (size_t) rows * w);
    const bool ok = a == b;
    std::printf("copy_rows_strided vs hggcMemcpy2DAsync (%lld rows of %lld of %lld): %s\n", (long long) rows,
                (long long) w, (long long) src_w, ok ? "bitwise equal" : "DIFFERENT");
    if (!ok) ++g_fail;
    hggcFree(ds); hggcFree(da); hggcFree(db);
}

}  // namespace

int main(int argc, char** argv) {
    int replays = 200;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--replays") && i + 1 < argc) replays = std::atoi(argv[++i]);
    int dev = 0;
    hggcDeviceProp prop{};
    ck(hggcGetDevice(&dev), "device");
    ck(hggcGetDeviceProperties(&prop, dev), "props");
    const bool supported = k::pdl_supported();
    std::printf("pdl_parity: %s (sm_%d%d), pdl_supported() = %d\n", prop.name, prop.major, prop.minor, (int) supported);

    hggcStream_t s = nullptr, side = nullptr;
    hggcEvent_t ef = nullptr, ej = nullptr;
    ck(hggcStreamCreateWithFlags(&s, hggcStreamNonBlocking), "stream");
    ck(hggcStreamCreateWithFlags(&side, hggcStreamNonBlocking), "stream");
    ck(hggcEventCreateWithFlags(&ef, hggcEventDisableTiming), "event");
    ck(hggcEventCreateWithFlags(&ej, hggcEventDisableTiming), "event");

    copy_rows_strided_check(s);

    std::mt19937 rng(1234);
    void* w_q8 = quant_weights(8, N, N, 32, 34, rng);
    void* w_iq4 = quant_weights(23, N, NB, 256, 136, rng);
    uint16_t* w_b1 = bf16_weights(NB, N, 0.02f, rng);
    uint16_t* w_b2 = bf16_weights(N, N, 0.02f, rng);
    Bufs b{};
    b.x0 = dalloc<float>((size_t) T * N);
    float** outs[] = {&b.y1, &b.y2, &b.y3, &b.y4, &b.y5, &b.y5c, &b.y6, &b.y7, &b.y8};
    constexpr int NOUT = 9;
    const size_t out_n[NOUT] = {(size_t) T * N, (size_t) T * NB, (size_t) T * N, (size_t) T * N, (size_t) T * N,
                                (size_t) T * N, (size_t) T * N, (size_t) T * N, (size_t) T * N};
    for (int i = 0; i < NOUT; ++i) *outs[i] = dalloc<float>(out_n[i]);
    const size_t qbytes = k::native_q8_1_bytes(N, T);
    b.q = dalloc<uint8_t>(qbytes);
    b.q2 = dalloc<uint8_t>(qbytes);
    b.stamps=dalloc<unsigned long long>(2);
    {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * N);
        for (auto& v : x) v = nd(rng);
        ck(hggcMemcpy(b.x0, x.data(), x.size() * 4, hggcMemcpyHostToDevice), "copy x");
        ck(hggcDeviceSynchronize(), "copy x sync");
    }

    size_t prog0, bad0, multi0, mixed0, prog1, bad1, multi1, mixed1;
    void* plain_control=nullptr;void* pdl_control=nullptr;
    hggcGraphExec_t plain = capture(false, b, w_q8, w_iq4, w_b1, w_b2, s, side, ef, ej, prog0, bad0, multi0, mixed0,plain_control);
    hggcGraphExec_t pdl = capture(true, b, w_q8, w_iq4, w_b1, w_b2, s, side, ef, ej, prog1, bad1, multi1, mixed1,pdl_control);
    const char* mode = std::getenv("STRATA_DF_PDL");
    const bool single = mode != nullptr && std::atoi(mode) == 2;
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    std::printf("PPU graph: ordinary capture %zu staging allocations; PDL capture %zu, lifecycle mismatches %zu\n",
                prog0, prog1, bad1);
    if (prog0 || bad0 || bad1 || (supported && !prog1)) ++g_fail;
#else
    std::printf("graph edges: ordinary capture %zu programmatic; PDL capture %zu programmatic, %zu not kernel to kernel, "
                "%zu nodes with a programmatic and a non-kernel in-edge, %zu into a node with other in-edges%s\n", prog0,
                prog1, bad1, mixed1, multi1, single ? " (STRATA_DF_PDL=2: must be 0)" : "");
    if (prog0 != 0 || bad1 != 0 || mixed1 != 0 || (single && multi1 != 0)) ++g_fail;
#if COMPATIBLE_RT_VERSION >= 12030
    if (supported && prog1 == 0) {
        std::printf("FAIL: PDL is supported here but the PDL capture has no programmatic edge (the test has no power)\n");
        ++g_fail;
    }
    if (!supported && prog1 != 0) {
        std::printf("FAIL: PDL is not supported here but the capture has programmatic edges\n");
        ++g_fail;
    }
#endif
#endif

    auto poison = [&]() {   // NaN bytes in every intermediate and output
        for (int i = 0; i < NOUT; ++i) ck(hggcMemsetAsync(*outs[i], 0xff, out_n[i] * 4, s), "poison");
        ck(hggcMemsetAsync(b.q, 0xff, qbytes, s), "poison");
        ck(hggcMemsetAsync(b.q2, 0xff, qbytes, s), "poison");
        ck(hggcMemsetAsync(b.stamps,0,16,s),"poison stamps");
    };
    poison();
    ck(hggcGraphLaunch(plain, s), "launch plain");
    ck(hggcStreamSynchronize(s), "sync plain");
    std::vector<std::vector<uint32_t>> ref;
    for (int i = 0; i < NOUT; ++i) ref.push_back(read(*outs[i], out_n[i]));
    long long nonfinite = 0;
    for (const auto& r : ref)
        for (uint32_t v : r) {
            float f;
            std::memcpy(&f, &v, 4);
            if (!std::isfinite(f)) ++nonfinite;
        }
    if (nonfinite) {
        std::printf("FAIL: the ordinary graph left %lld non-finite outputs (the data has no power)\n", nonfinite);
        ++g_fail;
    }
    int bad_replays = 0;
    for (int r = 0; r < replays; ++r) {
        poison();
        ck(hggcGraphLaunch(pdl, s), "launch pdl");
        ck(hggcStreamSynchronize(s), "sync pdl");
        bool same = true;
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
        same=k::ppu_device_pdl_ok(pdl_control);
#endif
        for (int i = 0; i < NOUT && same; ++i) same = read(*outs[i], out_n[i]) == ref[(size_t) i];
        unsigned long long ts[2]{}; ck(hggcMemcpy(ts,b.stamps,sizeof(ts),hggcMemcpyDeviceToHost),"read stamps");
        std::printf("PDL stamp ordering: %llu %llu\n",ts[0],ts[1]);
        if(!ts[0] || ts[1]<ts[0])same=false;
        if (!same) ++bad_replays;
    }
    std::printf("PDL graph vs ordinary graph over %d replays: %d differ\n", replays, bad_replays);
    if (bad_replays) ++g_fail;

    hggcGraphExecDestroy(plain);
    hggcGraphExecDestroy(pdl);
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    k::ppu_device_pdl_free(pdl_control);
#endif
    std::printf("pdl_parity: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}

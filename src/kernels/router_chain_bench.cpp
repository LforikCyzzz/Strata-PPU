// src/kernels/router_chain_bench.cpp - what the FFN-side router chain of one layer costs in a captured graph:
// the router GEMV (bf16 [512][2560], T rows), the top-10, the doorbell publish; 48 layers' worth with distinct
// weights (cold), as one graph, per-layer microseconds.  Bench only (no parity: the kernels are the engine's own).
//
//     build/router_chain_bench [T=2] [reps=20]
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <hggc_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

#define CK(x) do { hggcError_t e_ = (x); if (e_ != hggcSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hggcGetErrorString(e_)); std::exit(1); } } while (0)


int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int T = argc > 1 ? std::atoi(argv[1]) : 2;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    const int L = 48, N = 2560, NE = 512, KK = 10;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> w((size_t) NE * N);
    for (auto& x : w) {
        const float f = 0.05f * nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
    std::vector<float> xh((size_t) T * N);
    for (auto& x : xh) x = nd(rng);
    std::vector<uint16_t*> dw(L);
    for (int l = 0; l < L; ++l) {
        CK(hggcMalloc((void**) &dw[l], w.size() * 2));
        CK(hggcMemcpy(dw[l], w.data(), w.size() * 2, hggcMemcpyHostToDevice));
    }
    float *dx, *dlog, *dwt, *dxo;
    int32_t *dids, *dids_o, *dres;
    CK(hggcMalloc((void**) &dx, xh.size() * 4));
    CK(hggcMemcpy(dx, xh.data(), xh.size() * 4, hggcMemcpyHostToDevice));
    CK(hggcMalloc((void**) &dlog, (size_t) T * NE * 4));
    CK(hggcMalloc((void**) &dwt, (size_t) T * KK * 4));
    CK(hggcMalloc((void**) &dids, (size_t) T * KK * 4));
    CK(hggcMalloc((void**) &dids_o, (size_t) T * KK * 4));
    CK(hggcMalloc((void**) &dxo, xh.size() * 4));
    CK(hggcMalloc((void**) &dres, NE * 4));
    std::vector<int32_t> res(NE);
    for (int i = 0; i < NE; ++i) res[i] = i;
    CK(hggcMemcpy(dres, res.data(), NE * 4, hggcMemcpyHostToDevice));
    uint32_t* hseq;
    CK(hggcHostAlloc((void**) &hseq, 64, hggcHostAllocMapped | hggcHostAllocPortable));
    *hseq = 0;
    uint32_t* dseq;
    CK(hggcHostGetDevicePointer((void**) &dseq, hseq, 0));
    int* dz;
    CK(hggcMalloc((void**) &dz, 16));
    CK(hggcMemset(dz, 0, 16));
    hggcStream_t s;
    CK(hggcStreamCreate(&s));
    {   // outputs of the router GEMV for several shapes and token counts as FNV hashes: compare across STRATA_MMVF_PF=0/1
        const int shapes[][2] = {{2560, 512}, {2560, 256}, {2560, 64}, {1280, 513}, {640, 100}, {4096, 50}, {2048, 7}, {256, 33}, {8192, 90}};
        for (const auto& sh : shapes) {
            const int ni = sh[0], no = sh[1];
            std::vector<uint16_t> wh((size_t) no * ni);
            for (auto& v : wh) {
                const float f = 0.05f * nd(rng);
                uint32_t u;
                std::memcpy(&u, &f, 4);
                v = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
            }
            std::vector<float> xs((size_t) 8 * ni);
            for (auto& v : xs) v = nd(rng);
            uint16_t* dwp;
            float *dxp, *dyp;
            CK(hggcMalloc((void**) &dwp, wh.size() * 2));
            CK(hggcMemcpy(dwp, wh.data(), wh.size() * 2, hggcMemcpyHostToDevice));
            CK(hggcMalloc((void**) &dxp, xs.size() * 4));
            CK(hggcMemcpy(dxp, xs.data(), xs.size() * 4, hggcMemcpyHostToDevice));
            CK(hggcMalloc((void**) &dyp, (size_t) 8 * no * 4));
            for (int tk = 1; tk <= 8; ++tk) {
                CK(hggcMemset(dyp, 0xff, (size_t) 8 * no * 4));
                K::bf16_gemv_fp32_mmvf_multi(dxp, ni, dwp, dyp, no, ni, no, tk, s);
                CK(hggcStreamSynchronize(s));
                std::vector<float> yh((size_t) 8 * no);
                CK(hggcMemcpy(yh.data(), dyp, yh.size() * 4, hggcMemcpyDeviceToHost));
                unsigned long long h = 1469598103934665603ull;
                for (size_t b = 0; b < yh.size() * 4; ++b) h = (h ^ ((const unsigned char*) yh.data())[b]) * 1099511628211ull;
                std::printf("PARITY n_in %d n_out %d T %d hash %016llx\n", ni, no, tk, h);
            }
            hggcFree(dwp); hggcFree(dxp); hggcFree(dyp);
        }
    }
    hggcEvent_t e0, e1;
    CK(hggcEventCreate(&e0));
    CK(hggcEventCreate(&e1));
    {   // the BF16 GEMV by shape and token count, 48 distinct weight copies in one graph: us per call (STRATA_MMVF_PF=0 / 1 to compare)
        const int outs[] = {512, 256, 128, 64, 48, 8, 1};
        const int ins[] = {2560, 2560, 2560, 2560, 2560, 2560, 2560};
        for (int si = 0; si < 7; ++si) {
            const int no = outs[si], ni = ins[si];
            std::vector<uint16_t*> dws(L);
            for (int l = 0; l < L; ++l) {
                CK(hggcMalloc((void**) &dws[l], (size_t) no * ni * 2));
                CK(hggcMemcpy(dws[l], w.data(), (size_t) no * ni * 2 < w.size() * 2 ? (size_t) no * ni * 2 : w.size() * 2, hggcMemcpyHostToDevice));
            }
            for (int tk : {1, 2, 3, 4, 6}) {
                hggcGraph_t g;
                hggcGraphExec_t ge;
                CK(hggcStreamBeginCapture(s, hggcStreamCaptureModeThreadLocal));
                for (int l = 0; l < L; ++l) K::bf16_gemv_fp32_mmvf_multi(dx, N, dws[l], dlog, NE, ni, no, tk, s);
                CK(hggcStreamEndCapture(s, &g));
                CK(hggcGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                for (int i = 0; i < 5; ++i) CK(hggcGraphLaunch(ge, s));
                CK(hggcStreamSynchronize(s));
                std::vector<float> ms;
                for (int r = 0; r < reps; ++r) {
                    CK(hggcEventRecord(e0, s));
                    CK(hggcGraphLaunch(ge, s));
                    CK(hggcEventRecord(e1, s));
                    CK(hggcEventSynchronize(e1));
                    float m = 0;
                    CK(hggcEventElapsedTime(&m, e0, e1));
                    ms.push_back(m);
                }
                std::sort(ms.begin(), ms.end());
                std::printf("SHAPE n_in %d n_out %3d T %d : %6.2f us per call\n", ni, no, tk, 1e3 * ms[ms.size() / 2] / L);
                hggcGraphExecDestroy(ge);
                hggcGraphDestroy(g);
            }
            for (int l = 0; l < L; ++l) hggcFree(dws[l]);
        }
    }
    // mode bits: 1 mmvf, 2 route, 4 doorbell, 8 an empty kernel per layer (the node floor)
    const char* names[] = {"empty node", "mmvf", "route", "mmvf+route", "doorbell", "mmvf+doorbell", "route+doorbell", "mmvf+route+doorbell"};
    for (int mode = 0; mode < 8; ++mode) {
        hggcGraph_t g;
        hggcGraphExec_t ge;
        CK(hggcStreamBeginCapture(s, hggcStreamCaptureModeThreadLocal));
        for (int l = 0; l < L; ++l) {
            if (mode == 0) K::gpu_stamp((unsigned long long*) dz, 0, s);
            if (mode & 1) K::bf16_gemv_fp32_mmvf_multi(dx, N, dw[l], dlog, NE, N, NE, T, s);
            if (mode & 2) K::native_router_top10_multi(dlog, dids, dwt, T, s);
            if (mode & 4) K::doorbell_publish_res(dx, dids, dres, NE, (int64_t) T * N, (int64_t) T * KK, dxo, dids_o, dseq, s);
        }
        CK(hggcStreamEndCapture(s, &g));
        CK(hggcGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 5; ++i) CK(hggcGraphLaunch(ge, s));
        CK(hggcStreamSynchronize(s));
        std::vector<float> ms;
        for (int r = 0; r < reps; ++r) {
            CK(hggcEventRecord(e0, s));
            CK(hggcGraphLaunch(ge, s));
            CK(hggcEventRecord(e1, s));
            CK(hggcEventSynchronize(e1));
            float m = 0;
            CK(hggcEventElapsedTime(&m, e0, e1));
            ms.push_back(m);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("T %d %-20s : %6.2f us per layer (median of %d graphs of %d layers)\n", T, names[mode], 1e3 * ms[ms.size() / 2] / L, reps, L);
        hggcGraphExecDestroy(ge);
        hggcGraphDestroy(g);
    }
    return 0;
}

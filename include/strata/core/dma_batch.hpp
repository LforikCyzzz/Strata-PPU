#pragma once
// dma_batch.hpp - independent host-to-device blob copies as one submission: copy_blobs.
//
// The batched path is midhatn's (PR #807, MIT-compatible contribution): cudaMemcpyBatchAsync for independent
// pinned expert uploads on CUDA 13+, with the Windows alias lookup it found necessary.  eddoursul's fork (F12) uses
// the same call for the adaptive tier's and the prefetch's copies: under WDDM a copy submitted alone raises an
// interrupt when it lands, on the processor its GPU's interrupts go to; a batch raises one.
//
// Modes (STRATA_DMA_BATCH, read once; `dma_batch_mode()`):
//   0  one cudaMemcpyAsync per blob: exactly the loop the engine always ran
//   1  cudaMemcpyBatchAsync (CUDA 13+, groups of 2..128), the copies in any order, the batch in the stream's
//   2  as 1, plus CUDA 13.4's cudaMemcpyFlagPreferOverlapWithCompute (a hint)
// Native HGGC uses its own batch API in both enabled modes, without the CUDA overlap hint.
// Other builds (HIP, CUDA before 13) and every single copy or group over 128 take the loop.  A batch the
// runtime refuses is redone as the loop (with one warning), never dropped: readiness is signalled only for
// uploads that were submitted.
#include <hggc_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace strata::core {

/// The mode: STRATA_DMA_BATCH (0, 1, 2); unset = the engine's default (`default_mode`, set at the call site's first
/// use; 0 until a measured win makes it 1).
inline int dma_batch_mode(int default_mode = 0) {
    static const int mode = [default_mode] {
        const char* e = std::getenv("STRATA_DMA_BATCH");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : default_mode;
    }();
    return mode;
}

namespace detail {

// A registered Windows host pointer may differ from its device-visible alias; the batch API needs the alias
// (cudaMemcpyAsync(kind=HostToDevice) resolves it itself).  The experts' blobs are fixed, so each is looked up once.
inline hggcError_t host_alias(const void* p, const void** out) {
    static std::mutex mu;
    static std::unordered_map<const void*, const void*> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        const auto it = cache.find(p);
        if (it != cache.end()) { *out = it->second; return hggcSuccess; }
    }
    void* alias = nullptr;
    const hggcError_t e = hggcHostGetDevicePointer(&alias, const_cast<void*>(p), 0);
    if (e != hggcSuccess) return e;
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(p, alias);
    *out = alias;
    return hggcSuccess;
}

}  // namespace detail

/// `n` independent copies, dst[i] <- src[i] (bytes[i] each), on `stream`.  The sources are immutable pinned host
/// blobs and the destinations disjoint; the caller keeps them alive until the stream completes.  Ordering with
/// earlier and later work on the stream is that of the copies one by one.  Returns the first error (the loop
/// continues past none: the first failing copy ends it).
inline hggcError_t copy_blobs(void* const* dst, const void* const* src, const size_t* bytes, size_t n,
                              hggcStream_t stream, int batch_mode) {
    if (n == 0) return hggcSuccess;
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    constexpr size_t cap = 128;
    if (batch_mode != 0 && n > 1 && n <= cap) {
        std::array<void*, cap> srcs{}, dsts{};
        std::array<size_t, cap> sizes{};
        for (size_t i = 0; i < n; ++i) {
            srcs[i] = const_cast<void*>(src[i]);
            dsts[i] = dst[i];
            sizes[i] = bytes[i];
        }
        hggcMemcpyAttributes attr{};
        attr.srcAccessOrder = hggcMemcpySrcAccessOrderStream;
        size_t first = 0, failed = static_cast<size_t>(-1);
        const hggcError_t e = hggcMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), n,
                                                  &attr, &first, 1, &failed, stream);
        if (e == hggcSuccess) {
            if (std::getenv("STRATA_DMA_BATCH_AUDIT")) {
                static std::once_flag audit;
                std::call_once(audit, [batch_mode, n] {
                    std::fprintf(stderr, "STRATA_DMA_BATCH_AUDIT mode=%d submitted HGGC batch of %zu copies\n", batch_mode, n);
                });
            }
            return hggcSuccess;
        }
        static std::once_flag warned;
        std::call_once(warned, [e, failed] {
            std::fprintf(stderr, "strata: HGGC batch upload failed (%s, operation %zu); retrying one copy at a time\n",
                         hggcGetErrorString(e), failed);
        });
        (void) hggcGetLastError();
        // Replaying the immutable, disjoint copies on the same stream is safe even after a partial submission.
    }
#elif !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(COMPATIBLE_RT_VERSION) && COMPATIBLE_RT_VERSION >= 13000
    constexpr size_t cap = 128;
    if (batch_mode != 0 && n > 1 && n <= cap) {
        std::array<const void*, cap> srcs{};
        bool aliased = true;
        for (size_t i = 0; i < n; ++i)
            if (detail::host_alias(src[i], &srcs[i]) != hggcSuccess) { aliased = false; break; }
        if (aliased) {
            hggcMemcpyAttributes attr{};
            attr.srcAccessOrder = hggcMemcpySrcAccessOrderStream;
#if COMPATIBLE_RT_VERSION >= 13040
            if (batch_mode == 2) attr.flags = hggcMemcpyFlagPreferOverlapWithCompute;
#endif
            size_t first = 0;
            std::array<void*, cap> dsts{};
            std::array<size_t, cap> sizes{};
            for (size_t i = 0; i < n; ++i) { dsts[i] = dst[i]; sizes[i] = bytes[i]; }
            const hggcError_t e = hggcMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), n, &attr, &first, 1, stream);
            if (e == hggcSuccess) return hggcSuccess;
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "strata: hggcMemcpyBatchAsync failed (%s); the uploads go one copy at a time\n",
                             hggcGetErrorString(e));
            }
            (void) hggcGetLastError();
        }
    }
#else
    (void) batch_mode;
#endif
    for (size_t i = 0; i < n; ++i) {
        const hggcError_t e = hggcMemcpyAsync(dst[i], src[i], bytes[i], hggcMemcpyHostToDevice, stream);
        if (e != hggcSuccess) return e;
    }
    return hggcSuccess;
}

/// The verifier's form: `n` blobs of `bytes` each into consecutive slots of `dst`.
inline hggcError_t copy_expert_blobs(uint8_t* dst, const uint8_t* const* src, int n, size_t bytes,
                                     hggcStream_t stream, int batch_mode) {
    if (n <= 0) return hggcSuccess;
    constexpr size_t cap = 128;
    if (batch_mode == 0 || (size_t) n > cap) {   // the old loop, with no staging of its own
        for (int i = 0; i < n; ++i) {
            const hggcError_t e = hggcMemcpyAsync(dst + (size_t) i * bytes, src[i], bytes, hggcMemcpyHostToDevice, stream);
            if (e != hggcSuccess) return e;
        }
        return hggcSuccess;
    }
    void* d[cap] = {};   // plain arrays: nvcc on Linux (13.0, g++) rejects std::array<T, cap> here ("template argument 2 is invalid")
    const void* s[cap] = {};
    size_t b[cap] = {};
    for (int i = 0; i < n; ++i) { d[i] = dst + (size_t) i * bytes; s[i] = src[i]; b[i] = bytes; }
    return copy_blobs(d, s, b, (size_t) n, stream, batch_mode);
}

}  // namespace strata::core

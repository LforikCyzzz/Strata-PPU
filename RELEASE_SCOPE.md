# Strata-PPU release source scope

This is a local release candidate for the native HGGC port of Strata. It is derived from Strata, upstream commit `9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4`. The code snapshot has passed an independent native text and vision build and smoke test. It is not a published release.

## Project positioning

The earlier container-based port preserved the original CUDA programming interfaces through T-Head's CUDA-compatible toolchain and limited compatibility changes. The core contribution of this release candidate is the independent native HGGC port of runtime interfaces, operators and optimization mechanisms, enabling host-side inference without that compatibility container. The two PPU deployment routes and their measured results are documented in [benchmarks/README.md](benchmarks/README.md); historical NVIDIA comparisons are outside the public experimental scope.

## Source layout

- `src/`, `include/`, `cmake/`, `tests/`: native engine and correctness tests extracted from the final tested source tree.
- `.ppu_compat/`: Sailify-generated compatibility headers; see the separate Apache-2.0 license.
- `third_party/ppu-mmq/mmq-base-v2/` and `mmq-trellis/`: prepared HGGC GGML MMQ trees used by the tested build.
- `third_party/vision-hggc-overlay/llama.cpp/`: native HGGC vision backend overlay for a separate pinned llama.cpp checkout, including the modified MTMD clip.cpp.
- `tools/`, `serve/`, `strata_cli/`, `strata_control/`: upstream application and tooling source retained for review. Some optional application, platform-specific and asset paths are outside this initial release scope and have not been independently validated.

The SDK, device drivers, compilers, proprietary headers and runtime libraries, model weights, generated expert caches, binary profiles and local experiment logs are external and are not included.

## Locked upstream inputs

- Strata: `9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4`
- llama.cpp: `3cf03257f219afbe7334045ff7c6a06ac68c627d`
- Trellis reference: `f62fdead0` (agentionai/llama.cpp)
- Native SDK tested: `2.2.1-184ee6`

The engine build requires an independently acquired PPU SDK, the included cmake-hgcc module snapshot, and the pinned llama.cpp checkout. Configure the relocated MMQ directories using `STRATA_HGGC_MMQ_BASE_DIR` and `STRATA_HGGC_MMQ_DIR`. Vision is built separately from the upstream checkout with the overlay. See BUILD_PPU.md for build and deployment commands. See VALIDATION.md for independent build and smoke-test evidence; performance parity and broader scenario validation remain separate.




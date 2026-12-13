# What the Strata-PPU repository contains

The source here builds Strata for a Linux host with T-Head’s HGGC toolchain. We also tested an earlier container build that kept Strata’s CUDA calls. The [experiment log](benchmarks/README.md) describes both builds, and the [test record](VALIDATION.md) covers the native text and vision programs.

## Source directories

- `src/`, `include/`, `cmake/`, `tests/`: native engine and correctness tests used in the native build.
- `.ppu_compat/`: Sailify-generated compatibility headers; see the separate Apache-2.0 license.
- `third_party/ppu-mmq/mmq-base-v2/` and `mmq-trellis/`: GGML code adapted for quantized matrix multiplication on HGGC.
- `third_party/vision-hggc-overlay/llama.cpp/`: native HGGC vision backend overlay for a separate pinned llama.cpp checkout, including the modified MTMD clip.cpp.
- `tools/`, `serve/`, `strata_cli/`, `strata_control/`: upstream application and tooling source retained for review. We tested the Linux engine separately. The optional applications, platform-specific code and assets have not all been tested.

The SDK, device drivers, compilers, proprietary headers and runtime libraries, model weights, generated expert caches, binary profiles and local experiment logs are external and are not included.

## Versions used for the tests

The identifiers below select the exact source revisions we used. Use them when comparing changes or repeating a build.

- Strata: `9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4`
- llama.cpp: `3cf03257f219afbe7334045ff7c6a06ac68c627d`
- Trellis reference: `f62fdead0` (agentionai/llama.cpp)
- Native SDK tested: `2.2.1-184ee6`

## Building from these sources

Install the PPU SDK separately and check out the llama.cpp revision above. The repository includes cmake-hgcc. If you move the MMQ sources, set `STRATA_HGGC_MMQ_BASE_DIR` and `STRATA_HGGC_MMQ_DIR` to their new locations. The [build guide](BUILD_PPU.md) explains how to build the text engine and apply the vision changes to a separate copy of llama.cpp.

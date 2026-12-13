# Strata-PPU source files and dependencies

This repository contains the Linux host version of Strata built with T-Head’s HGGC toolchain. The [experiment log](benchmarks/README.md) also covers the earlier container build, which retained Strata’s CUDA calls. The [test record](VALIDATION.md) documents the native text and vision programs.

## Source directories

- `src/`, `include/`, `cmake/`, `tests/`: engine source, build configuration and correctness tests.
- `.ppu_compat/`: Sailify-generated compatibility headers; see the separate Apache-2.0 license.
- `third_party/ppu-mmq/mmq-base-v2/` and `mmq-trellis/`: GGML code adapted for quantized matrix multiplication on HGGC.
- `third_party/vision-hggc-overlay/llama.cpp/`: native HGGC vision backend overlay for a separate pinned llama.cpp checkout, including the modified MTMD clip.cpp.
- `tools/`, `serve/`, `strata_cli/`, `strata_control/`: upstream application and tooling source retained for review. We tested the Linux engine separately. The optional applications, platform-specific code and assets have not all been tested.

Obtain the SDK, drivers, compilers, proprietary headers, runtime libraries and model weights separately. The repository excludes generated expert caches, binary profiles and local experiment logs.

## Versions used for the tests

Use these revision identifiers to retrieve the exact source versions used in the tests.

- Strata: `9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4`
- llama.cpp: `3cf03257f219afbe7334045ff7c6a06ac68c627d`
- Trellis reference: `f62fdead0` (agentionai/llama.cpp)
- Native SDK tested: `2.2.1-184ee6`

## Tested source snapshot

The [build and inference tests](VALIDATION.md) used a snapshot of 1,610 files, excluding model weights and private logs. The SHA-256 digest below identifies the file manifest for that snapshot, before later documentation edits. To check a copy of the original manifest, compare its SHA-256 digest with this value.

`37166d86f27489cd092ad84a95ea7ac05ebee6bf552819118b4c77bd03ed51d7`

## Building from these sources

Install the PPU SDK separately and check out the llama.cpp revision above. The repository includes cmake-hgcc. If you move the MMQ sources, set `STRATA_HGGC_MMQ_BASE_DIR` and `STRATA_HGGC_MMQ_DIR` to their new locations. The [build guide](BUILD_PPU.md) explains how to build the text engine and apply the vision changes to a separate copy of llama.cpp.

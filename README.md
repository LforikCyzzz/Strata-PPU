# Strata-PPU

**Native HGGC adaptation of the Strata MoE inference engine for T-Head PPU ZW810E.**

English | [简体中文](README.zh-CN.md)

Strata-PPU is a source-level port of the [upstream Strata](https://github.com/Niko1221/Strata) inference engine to the native PPU software stack. It retains Strata's existing model layout, inference algorithms and expert-cache design, while adapting the runtime, kernels and acceleration paths to HGGC. The native engine has been independently built and has completed real text and vision inference on ZW810E outside the CUDA-compatible container.

> The validated scope is the native Linux inference engine, not every upstream desktop application, platform, model or hardware-specific feature.

## Two adaptation routes

| Route | Approach | Role |
|---|---|---|
| Container-based compatibility port | Use T-Head's CUDA-compatible toolchain; retain original CUDA programming interfaces with limited compatibility changes. | Establish deployment feasibility on PPU. |
| **Native HGGC port (core contribution)** | Migrate runtime interfaces, computation kernels and relevant optimization mechanisms into the native HGGC ecosystem. Build and execute outside the CUDA compatibility container. | Deliver an independent native PPU inference engine. |

The container-compatible deployment is evidence of feasibility; the source in this repository focuses on the native port. The project retains Strata model formats, expert scheduling and inference logic, and verifies upstream functionality.

## Technical contributions

- **Native build and runtime:** HG language compilation and CMake integration, HGGC runtime and acBLAS, direct native library linkage.
- **Kernel migration:** quantized matrix-vector/matrix-matrix operations, MoE expert gate/up/down projections and fused kernels, with precision and reduction-order fixes.
- **Acceleration mechanisms:** batch DMA through hggcMemcpyBatchAsync, PDL functional implementation using device signaling and dependency scheduling, HGGC WMMA and MMQ paths, and substitutes for unsupported CUDA cluster-dependent selection operations.
- **Engine capabilities:** expert cache, graph execution, KV resizing, multi-card splitting, batching, MTP and a native vision backend.
- **Reproducibility:** pinned third-party sources, model verification, guarded device selection, independent text/vision builds and recorded correctness tests.

Sailify assists source conversion, and cmake-hgcc assists build-system migration. Manual implementation and numerical validation are required where direct API translation is insufficient. 

See [native porting details and source locations](PPU_PORTING.md).

## Measured results on PPU

Model: Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S. The throughput tables below show **independent PPU experimental settings**, not a hardware ranking. Each setting uses one warm-up and three formal trials, with the median reported and 64 generated tokens.

### Container-based port

| Expert cache | Prompt tokens | Prefill (tokens/s) | Decode (tokens/s) |
|---|---:|---:|---:|
| Fixed, 37.19 GiB | 97 | 104.63 | 34.93 |
| Fixed, 37.19 GiB | 539 | 180.52 | 34.17 |
| Fixed, 37.19 GiB | 2089 | 199.75 | 34.12 |
| Automatic, 46.84 GiB | 97 | 102.48 | 44.31 |
| Automatic, 46.84 GiB | 539 | 174.36 | 43.07 |
| Automatic, 46.84 GiB | 2089 | 191.90 | 42.06 |

### Native HGGC port

Fixed expert cache: 19,523 slots, 37.19 GiB.

| Prompt tokens | Prefill (tokens/s) | Decode (tokens/s) | Compute time (s) |
|---:|---:|---:|---:|
| 97 | 54.69 | 25.40 | 4.262 |
| 539 | 142.97 | 25.48 | 6.275 |
| 2089 | 172.74 | 25.57 | 14.591 |

Using the native 2,089-token prompt configuration as the baseline, the prefill chunk size was changed from 64 to 2,048 tokens. Prefill throughput increased from 172.74 to 450.73 tokens/s (160.93%); decode throughput decreased from 25.57 to 25.02 tokens/s. The combined prefill and decode compute time decreased from 14.591 to 7.185 seconds (50.76%). Both settings generated 64 tokens with identical token ID sequences.

[Experimental methods, full statistics, raw measurements and figures](benchmarks/README.md).

[Technical report (Chinese)](TECHNICAL_REPORT.zh-CN.md)

## Build and run

Validated environment: Linux x86-64, T-Head ZW810E, HGGC SDK 2.2.1-184ee6, GCC 10.2.1, CMake 3.26.5, Python 3.10+ recommended. The model requires approximately 83.62 GB of disk space plus pack/build storage. SDK, device drivers and models must be obtained separately under their applicable terms.

From the repository root, after installing the SDK:

```bash
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp-pinned
git -C ../llama.cpp-pinned checkout --detach 3cf03257f219afbe7334045ff7c6a06ac68c627d

export PPU_SDK=/path/to/PPU_SDK
export PPU_HOME="$PPU_SDK"
export PPU_PATH="$PPU_SDK"
export PATH="$PPU_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$PPU_SDK/targets/x86_64-linux/lib"

python3 tools/build_ppu.py \
  --sdk "$PPU_SDK" --cmake-hgcc third_party/cmake-hgcc \
  --llama-dir ../llama.cpp-pinned --build-dir build-ppu --jobs 4 --dry-run
# Review the configuration, then rerun without --dry-run.
```

The build helper uses a new build directory and hides accelerator devices during compilation. For model acquisition, SHA-256 verification, CPU packing, tokenization, explicit device selection, smoke inference and output decoding, follow the full [build and deployment guide](BUILD_PPU.md). Only use an allocated and idle physical accelerator after confirming its host-to-runtime mapping; the helper rejects mismatches. The guide also includes the optional native vision build. Do not use upstream CUDA auto-installation for this native port.

## Validation and current limitations

- Independent native text and vision executables built successfully, linked to HGGC/acBLAS, and ran real model inference outside the compatibility container.
- 130 available upstream test paths have been verified.
- See [independent build validation](VALIDATION.md).

Current validation covers the core native inference paths and the explicitly tested functions and model configurations. Future work focuses on native performance tuning and broader real-model coverage.

## Repository map

| Path | Purpose |
|---|---|
| [src/](src/), [include/](include/) | Native engine and kernels |
| [cmake/](cmake/), [third_party/](third_party/) | Native build integration and prepared dependencies |
| [tests/](tests/) | Correctness tests |
| [tools/](tools/) | Build, model verification and smoke-test helpers |
| [benchmarks/](benchmarks/) | Experimental evidence and validation matrix |
| [BUILD_PPU.md](BUILD_PPU.md) | Build and run instructions |
| [PPU_PORTING.md](PPU_PORTING.md) | Technical migration and source changes |
| [RELEASE_SCOPE.md](RELEASE_SCOPE.md) | Source and release boundaries |

## Attribution and license

Based on upstream Strata commit `9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4`. The original inference algorithm and project belong to their upstream authors. See [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [licenses/](licenses/) for applicable licenses and attribution. This port does not distribute the proprietary SDK, model weights, or device drivers.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for contribution and responsible disclosure guidance.

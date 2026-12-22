# Strata-PPU

English | [简体中文](README.zh-CN.md)

Strata-PPU runs [Strata](https://github.com/Niko1221/Strata) on the T-Head ZW810E. The engine builds on a Linux host and supports text and vision inference without a CUDA compatibility container. The port keeps Strata’s model format, inference algorithm and expert cache.

Start with the [build guide](BUILD_PPU.md) or browse the [source changes by component](PPU_PORTING.md). The [technical report](TECHNICAL_REPORT.zh-CN.md) describes the experiments in Chinese.

## Native implementation

The initial container build retained Strata’s CUDA interfaces with minor changes for T-Head’s compatibility toolchain. This repository contains the Linux host version, which calls the PPU libraries directly.

Sailify translated common CUDA calls and headers, while cmake-hgcc added HG support to CMake. The remaining work focused on memory management, numerical accuracy and scheduling.

- The engine calls HGGC to manage device memory, streams and graphs, and uses acBLAS for matrix operations.
- We adapted quantized matrix multiplication (MMQ), tiled matrix operations (WMMA) and fused expert projections, checking the effects of rounding and accumulation order against reference outputs.
- The engine can batch weight transfers with `hggcMemcpyBatchAsync`. Device signals let a dependent kernel load weights early while it waits for the preceding kernel to finish writing its results.

## Single-card measurements

Each run used Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S to generate 64 tokens. The tables report medians from three timed runs per setting after one warm-up. Prefill and decode throughput measure input and output tokens per second, respectively.

### Expert caching in the container

| Expert cache | Prompt tokens | Prefill (tokens/s) | Decode (tokens/s) |
|---|---:|---:|---:|
| Fixed, 37.19 GiB | 97 | 104.63 | 34.93 |
| Fixed, 37.19 GiB | 539 | 180.52 | 34.17 |
| Fixed, 37.19 GiB | 2089 | 199.75 | 34.12 |
| Automatic, 46.84 GiB | 97 | 102.48 | 44.31 |
| Automatic, 46.84 GiB | 539 | 174.36 | 43.07 |
| Automatic, 46.84 GiB | 2089 | 191.90 | 42.06 |

### Native HGGC port

We fixed the expert cache at 19,523 slots (37.19 GiB) and used 64-token prefill chunks. Compute time includes prefill and decode only.

| Prompt tokens | Prefill (tokens/s) | Decode (tokens/s) | Compute time (s) |
|---:|---:|---:|---:|
| 97 | 54.69 | 25.40 | 4.262 |
| 539 | 142.97 | 25.48 | 6.275 |
| 2089 | 172.74 | 25.57 | 14.591 |

For the 2,089-token prompt, increasing the prefill chunk size from 64 to 2,048 tokens cut combined prefill and decode time from 14.591 to 7.185 seconds (50.76%). Prefill throughput rose from 172.74 to 450.73 tokens/s (160.93%), while decode throughput fell slightly from 25.57 to 25.02 tokens/s. All eight recorded runs across both chunk sizes, including warm-ups, returned the same 64 IDs. See the [input and output IDs](benchmarks/tokens/) and [replay instructions](benchmarks/README.md#native-replay). Greedy decoding can still diverge on a repeat run.

The [benchmark tables and trial logs](benchmarks/README.md) include time to first token and total process time.

## Build and run

We tested Linux x86-64 with a ZW810E, HGGC SDK 2.2.1-184ee6, GCC 10.2.1 and CMake 3.26.5. Use Python 3.10 or later. Allow 83.62 GB for the two model files, plus space for the build and packed tensors. Obtain the SDK, drivers and weights separately under their respective licenses.

After installing the SDK, run these commands from the repository root.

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

The script uses a fresh build directory and hides accelerators during compilation. Follow the [deployment guide](BUILD_PPU.md) to verify the weights, pack the model and select an idle device assigned to you. Check the host and runtime device identities before inference. The upstream CUDA installer targets a different build.

## Test coverage

The [historical inventory](benchmarks/validation_inventory.csv) records a working path for 130 of 146 checks. This total includes synthetic cases and separate reference builds. See [test prerequisites](VALIDATION.md#test-inventory). These covered graph execution, cache resizing, two-card inference, batching and multi-token prediction. The tests excluded desktop applications and other platforms.

The [test record](VALIDATION.md) distinguishes full IQ3_S inference from small numerical tests for formats such as NVFP4 and Trellis/Gyro.

## Repository map

| Path | Purpose |
|---|---|
| [src/](src/), [include/](include/) | Native engine and kernels |
| [cmake/](cmake/), [third_party/](third_party/) | Native build integration and prepared dependencies |
| [tests/](tests/) | Correctness tests |
| [tools/](tools/) | Build, model verification and smoke-test helpers |
| [benchmarks/](benchmarks/) | Trial data and summary statistics |
| [BUILD_PPU.md](BUILD_PPU.md) | Build and run instructions |
| [PPU_PORTING.md](PPU_PORTING.md) | Technical migration and source changes |
| [RELEASE_SCOPE.md](RELEASE_SCOPE.md) | Source and release boundaries |

## Credits and licensing

We thank the [College of Computer and Information Engineering](https://jsjxy.xauat.edu.cn/xygk/xyjs.htm) and the [Office of Network and Information Management](https://nic.xauat.edu.cn/bmgk/bmjs.htm) at Xi’an University of Architecture and Technology for supporting this project. Both teams helped us secure computing resources, configure the hardware and software, and resolve technical issues as we set up the test environment, deployed the model, and measured inference performance. Their support made it possible for us to port and optimize the Strata inference engine for the T-Head PPU.

Niko1221 and the Strata contributors developed the [original inference engine](https://github.com/Niko1221/Strata/commit/9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4). This port adapts their implementation to the ZW810E.

The [MIT license](LICENSE) retains the original copyright notice. Check the [third-party notices](THIRD_PARTY_NOTICES.md) and [component licenses](licenses/) before redistributing the code.

See the [contribution guide](CONTRIBUTING.md) for patches and the [security policy](SECURITY.md) for private reports.

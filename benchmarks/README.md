# PPU adaptation and experimental results

## Two adaptation routes

- **Container-based compatibility port:** use T-Head's CUDA-compatible toolchain, preserve Strata's original CUDA programming interfaces, and make limited compatibility changes to run the engine in a PPU container. This establishes the feasibility of deployment.
- **Native host-side HGGC port (core contribution):** migrate Strata's CUDA runtime interfaces, kernels, and relevant optimization mechanisms into the native PPU HGGC ecosystem, including HGGC/acBLAS integration and platform-specific implementations or functional substitutes. The resulting engine is independently built and runs outside the CUDA-compatible container.

Both routes were validated on T-Head PPU ZW810E. Results below are presented independently, not as a hardware ranking or a claim that the native route is universally faster.

## Container-based port: inference results

Model: Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S. Each setting used one warm-up and three formal trials, generating 64 tokens; values are medians.

| Expert cache | Prompt tokens | Prefill (tokens/s) | Decode (tokens/s) | TTFT (s) |
|---|---:|---:|---:|---:|
| Fixed, 37.19 GiB | 97 | 104.63 | 34.93 | 1.307 |
| Fixed, 37.19 GiB | 539 | 180.52 | 34.17 | 3.356 |
| Fixed, 37.19 GiB | 2089 | 199.75 | 34.12 | 10.829 |
| Auto, 46.84 GiB | 97 | 102.48 | 44.31 | 1.301 |
| Auto, 46.84 GiB | 539 | 174.36 | 43.07 | 3.444 |
| Auto, 46.84 GiB | 2089 | 191.90 | 42.06 | 11.235 |

[Container-only cache experiments](container_cache_runs.csv): 24 records, including 18 formal trials and six warm-ups. These are the earlier container deployment measurements, with their own settings.

## Native HGGC port: core contribution and verification

The independent source build and native host execution verified actual text and vision inference, graph execution, KV resizing, two-card splitting, batching, MTP, and quantized fixtures. Synthetic fixtures verify the tested paths, not every full pretrained model.

130 available upstream test paths have been verified.

[Independent build and inference validation](../VALIDATION.md) · [Native porting notes](../PPU_PORTING.md)

### Native inference measurements

Model and generation length as above. Native matched settings used 19,523 expert cache slots (37.19 GiB).

| Prompt tokens | Prefill (tokens/s) | Decode (tokens/s) | Compute (s) | TTFT (s) | Process wall time (s) |
|---:|---:|---:|---:|---:|---:|
| 97 | 54.69 | 25.40 | 4.262 | 2.683 | 27.065 |
| 539 | 142.97 | 25.48 | 6.275 | 4.683 | 28.963 |
| 2089 | 172.74 | 25.57 | 14.591 | 13.013 | 37.460 |

Using the native 2,089-token prompt configuration as the baseline, the prefill chunk size was changed from 64 to 2,048 tokens. Prefill throughput increased from 172.74 to 450.73 tokens/s (160.93%); decode throughput decreased from 25.57 to 25.02 tokens/s. The combined prefill and decode compute time decreased from 14.591 to 7.185 seconds (50.76%). Both settings generated 64 tokens with identical token ID sequences.


## Measurement records

- [Raw formal and warm-up records](performance_runs.csv): 16 measurements for the four reported native settings, including 12 formal trials.
- [Per-setting statistics](performance_summary.csv): medians and complete ranges.

Prompt lengths 97, 539 and 2089 correspond to prefill counters 96, 538 and 2088. Compute time is prefill plus decode; wall time additionally includes startup, loading, and other overhead. TTFT is recorded independently. The output SHA-256 digest uses comma-separated decimal token IDs without whitespace. No statistical significance claims are made. No NVIDIA benchmark is presented here; the release focuses on the two PPU adaptation routes.

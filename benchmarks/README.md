# Single-card inference on the T-Head ZW810E

Each run used Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S to generate 64 tokens from a prompt of 97, 539 or 2,089 tokens. The tables report medians from three timed runs per setting after one warm-up. TTFT is the time to the first output token.

## Expert cache size and decoding throughput in the container

The container build used T-Head’s CUDA-compatible toolchain. Allowing the engine to size the cache increased its capacity from 37.19 to 46.84 GiB. Decode throughput rose at all three prompt lengths, while prefill throughput fell slightly.

| Expert cache | Prompt tokens | Prefill (tokens/s) | Decode (tokens/s) | TTFT (s) |
|---|---:|---:|---:|---:|
| Fixed, 37.19 GiB | 97 | 104.63 | 34.93 | 1.307 |
| Fixed, 37.19 GiB | 539 | 180.52 | 34.17 | 3.356 |
| Fixed, 37.19 GiB | 2089 | 199.75 | 34.12 | 10.829 |
| Auto, 46.84 GiB | 97 | 102.48 | 44.31 | 1.301 |
| Auto, 46.84 GiB | 539 | 174.36 | 43.07 | 3.444 |
| Auto, 46.84 GiB | 2089 | 191.90 | 42.06 | 11.235 |

The [container log](container_cache_runs.csv) contains six warm-ups and 18 measured runs.

## Native inference time

The native build called HGGC and acBLAS directly. The measurements below used a fixed expert cache of 19,523 slots (37.19 GiB) and a prefill chunk size of 64 tokens. Because the container and host experiments used different builds, their timings do not isolate the cost of running in a container.

| Prompt tokens | Prefill (tokens/s) | Decode (tokens/s) | Compute (s) | TTFT (s) | Process wall time (s) |
|---:|---:|---:|---:|---:|---:|
| 97 | 54.69 | 25.40 | 4.262 | 2.683 | 27.065 |
| 539 | 142.97 | 25.48 | 6.275 | 4.683 | 28.963 |
| 2089 | 172.74 | 25.57 | 14.591 | 13.013 | 37.460 |

### Changing the chunk size for the longest prompt

For the 2,089-token prompt, increasing the prefill chunk size from 64 to 2,048 tokens cut combined prefill and decode time from 14.591 to 7.185 seconds (50.76%). Prefill throughput rose from 172.74 to 450.73 tokens/s (160.93%), while decode throughput fell slightly from 25.57 to 25.02 tokens/s. Both chunk sizes produced the same sequence of 64 token IDs.

## Functional tests

The native Linux build underwent 130 applicable upstream tests. The checks covered text and vision inference, graph execution, KV cache resizing, two-card inference, batching and multi-token prediction (MTP). For some quantization formats, tests used small synthetic inputs. Those results apply only to the operations tested. See the [build and inference results](../VALIDATION.md) and [porting notes](../PPU_PORTING.md).

## Checking the results

The engine handles the final prompt token during the first generation step. The prefill counters therefore read 96, 538 and 2,088. To reproduce the compute column, add prefill and decode times for each run before taking the median. Process time also includes startup and model loading.

The [native log](performance_runs.csv) includes four warm-ups and 12 measured runs. Filter out warm-ups before comparing with the [medians and ranges](performance_summary.csv). To check a generated sequence, write its decimal token IDs separated by commas with no whitespace and compute the SHA-256 digest.

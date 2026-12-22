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

For the 2,089-token prompt, increasing the prefill chunk size from 64 to 2,048 tokens cut combined prefill and decode time from 14.591 to 7.185 seconds (50.76%). Prefill throughput rose from 172.74 to 450.73 tokens/s (160.93%), while decode throughput fell slightly from 25.57 to 25.02 tokens/s. All eight recorded runs across both chunk sizes, including warm-ups, returned the same 64 IDs. See the [input and output IDs](tokens/) and [replay instructions](#native-replay). Greedy decoding can still diverge on a repeat run.

## Functional tests

The [historical inventory](validation_inventory.csv) records a working path for 130 of 146 checks. This total includes synthetic cases and separate reference builds. See [test prerequisites](../VALIDATION.md#test-inventory). The checks covered text and vision inference, graph execution, KV cache resizing, two-card inference, batching and multi-token prediction (MTP). For some quantization formats, tests used small synthetic inputs. Those results apply only to the operations tested. See the [build and inference results](../VALIDATION.md) and [porting notes](../PPU_PORTING.md).

## Checking the results

The engine handles the final prompt token during the first generation step. The prefill counters therefore read 96, 538 and 2,088. To reproduce the compute column, add prefill and decode times for each run before taking the median. Process time also includes startup and model loading.

The [native log](performance_runs.csv) includes four warm-ups and 12 measured runs. Filter out warm-ups before comparing with the [medians and ranges](performance_summary.csv). To check a generated sequence, write its decimal token IDs separated by commas with no whitespace and compute the SHA-256 digest.

## Native replay

The [three original prompts](tokens/) ask for a field report on a library during a power outage. They differ in the number of background records. A different prompt of the same length can route tokens to different experts. Use the original files to compare timings.

Run from the repository root after [building the engine and verifying the profile and device](../BUILD_PPU.md). Start from a clean shell without other `STRATA_*` overrides. Use a single assigned idle card. The following Bash script reproduces the four published settings with separate log files. It omits the unpublished tuning arms interleaved in the original trials. The historical binary had SHA-256 `98d7d5b43c6b045350e8704ed1f101573e0a2a13c79007668e6de059c4ac225f`. Rebuilt binaries, machine load and scheduling can affect both throughput and outputs.

```bash
(
  set -euo pipefail
  export HGGC_VISIBLE_DEVICES="${PPU_UUID:?set verified single-device UUID}"
  export STRATA_PREFILL_MMQ=0 STRATA_PF_FUSED=0 STRATA_PF_WMMA=0 STRATA_PF_WMMA2=0
  export STRATA_QSA_CLUSTER=0 STRATA_ARGMAX_MULTI=0 STRATA_DF_PDL=0
  export STRATA_DMA_BATCH=0 STRATA_PREFILL_CPU_SHARE=0
  model=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S
  logs=$(mktemp -d)
  echo "$logs"
  for repeat in 0 1 2 3; do
    for arm in short-matched medium-matched long-matched long-chunk-only; do
      chunk=64
      if [[ $arm == long-chunk-only ]]; then chunk=2048; fi
      prefix="$logs/$arm-$repeat"
      timeout 300 build-ppu/strata --pack packs/iq3_s \
        --native "models/iq3_s/$model-00001-of-00002.gguf" \
        --ple-gguf "models/iq3_s/$model-00002-of-00002.gguf" \
        --tokens-file "benchmarks/tokens/${arm%%-*}.tokens" \
        --expert-profile data/expert-profile.bin --max-context 4096 --max-new 64 \
        --expert-cache 15000 --vram-reserve-mib 4096 --prefill "$chunk" \
        --spec 2 --greedy --stats >"$prefix.stdout" 2>"$prefix.stderr"
    done
  done
)
```

Repeat 0 is the warm-up. [Recorded output IDs](tokens/outputs.jsonl) join to [the timing CSV](performance_runs.csv) by `cohort`, `arm` and `repeat`. Run `python3 tools/verify_ppu_records.py` to check the input hashes, output hashes and long-prompt sequences without a PPU. Pass `--logs DIR` to compare new logs with these historical outputs. A mismatch reports the first different token.

To test whether both chunk sizes agree within a fresh run, pass `--long-replay DIR`. This compares the eight new long-prompt logs with each other. Use `--logs DIR` to test whether the replay also matches the published token IDs.

### Long-prompt replay on ZW810E

We reran the archived native engine with the published 2,089-token input. Each of four rounds ran the 64-token chunk setting followed by the 2,048-token setting. Each run generated 64 tokens. We compared every position with the published long-prompt output and checked each output digest.

| Prefill chunk limit | Runs including warm-up | Matching token positions |
|---:|---:|---:|
| 64 | 4 | 256 / 256 |
| 2,048 | 4 | 256 / 256 |

These results apply to the binary and prompt identified above. For a different prompt, use the within-run comparison to check consistency across repetitions.

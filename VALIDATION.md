# Building and testing Strata on the ZW810E

We built the text engine and vision encoder from a separate source directory on Linux x86-64, using HGGC SDK 2.2.1-184ee6, CMake 3.26.5, GCC 10.2.1 and the [llama.cpp version listed here](RELEASE_SCOPE.md). Both programs linked directly to HGGC and acBLAS and ran without NVIDIA’s CUDA runtime or cuBLAS.

## Build and inference results

| Test | Result |
|---|---|
| Text engine fresh build | Exited with status 0 |
| Vision encoder fresh build | Exited with status 0 |
| IQ3_S model shards (83.62 GB) | Both sizes and SHA-256 verified |
| CPU model pack rebuild | 1,079 tensors, including 302 that the engine reads directly from the GGUF files |
| Tokenizer and chat template | 24 input tokens |
| Single-card text generation | 16 generated tokens, decoded successfully |
| Vision encoder execution | 617 accelerator calculation nodes, 0 CPU calculation nodes and 206 metadata nodes |
| Vision → language engine | red / blue / repeat red produced Red / Blue / Red |

The host prepared both images before the PPU encoded them. Compared with the CPU reference, the encoded features had a cosine similarity of 0.999883527 for the red image and 0.999882948 for the blue image.

A single run generated 16 tokens at 22.40 tokens/s and confirmed that the token IDs decoded to readable text. For repeated measurements with 64 output tokens, see the [benchmark tables](benchmarks/README.md).

## Reproducing the build

The [build guide](BUILD_PPU.md) recommends Python 3.10 or later. The test host had Python 3.9 and the required packages in a private environment. We used a temporary workaround for newline handling in `pathlib` and a separate interpreter with `ctypes` to check the device identity. We installed no system packages.

The [source snapshot and checksum](RELEASE_SCOPE.md#tested-source-snapshot) identify the 1,610 files used for these tests, before later documentation edits.

## Test inventory

The [inventory](benchmarks/validation_inventory.csv) records 146 entries from the December 7, 2026 review. Filtering `classification` for `已验证可用路径` gives 130 entries, including synthetic cases and checks against separate reference builds. The other 16 include missing fixtures, unavailable hardware, and platform-specific tests. The review combined several builds and standalone programs. No single CTest run produced this count. The original command line for every entry is not available.

### Linux recheck on ZW810E

We reran ten distinct CTest cases across two builds. All ten passed. CTest also ran IQ fixture generation as a prerequisite for the device test. We count it once.

| Scope | CTest names | Passed |
|---|---|---:|
| Separate Trellis CPU build | `native_hadamard_test`, `tq_cpu_parity`, `tq_cpu_parity_avx2` | 3 |
| Fixture generation and CPU instruction check | `iq_parity_fixtures`, `isa_guard_check` | 2 |
| Single PPU | `iq_parity`, `dma_batch_parity`, `pf_wmma_parity`, `fusions_parity`, `ple_parity` | 5 |

We also built `gdn_chunk_bench` without benchmarking it. Eight offline checks covered the device-selection scripts. The updated launcher ran the existing native IQ3_S engine on one PPU selected by number and generated 16 tokens with exit code 0. None of these checks changes the historical count.

### Building the test targets

Run the following from the repository root. The first command lists the historical names. The second group configures the current checkout and runs a reproducible subset. Use the SDK environment and pinned llama.cpp from [BUILD_PPU.md](BUILD_PPU.md). Use the same Python 3 interpreter with NumPy and the dependencies of the pinned gguf-py throughout. If using python3.9, for example, replace python3 in both the script calls and command -v. Check that CTest lists both iq_parity_fixtures and iq_parity before proceeding.

```bash
python3 - <<'PY'
import csv
with open('benchmarks/validation_inventory.csv', encoding='utf8') as f:
    rows = list(csv.DictReader(f))
names = [r['upstream_test'] for r in rows if r['classification'] == '已验证可用路径']
print(*names, sep='\n')
print(len(names), 'of', len(rows))
PY

python3 tools/build_ppu.py --sdk "$PPU_SDK" --llama-dir ../llama.cpp-pinned \
  --build-dir build-check --tests --configure-only
HGGC_VISIBLE_DEVICES=-1 cmake -S . -B build-check -DIQ_FIXTURE_PYTHON="$(command -v python3)"
HGGC_VISIBLE_DEVICES=-1 cmake --build build-check -j 4 --target \
  dma_batch_parity pf_wmma_parity iq_parity fusions_parity gdn_chunk_bench strata_kernels_cpu ple_parity
ctest --test-dir build-check -N -R '^(iq_parity_fixtures|isa_guard_check|dma_batch_parity|pf_wmma_parity|iq_parity|fusions_parity)$'
ctest --test-dir build-check --no-tests=error --output-on-failure -R '^(iq_parity_fixtures|isa_guard_check)$'
```

Run `python -B tools/test_ppu_device.py` to check the selection scripts offline with simulated device reports. These checks are separate from the historical inventory.

For the HGGC WMMA test alone, with Python 3.8+ detected by CMake, set PPU_INDEX to the assigned host index. The wrapper checks PPU-SMI for an idle card and passes its PCI address to the binary for a runtime cross-check.

```bash
HGGC_VISIBLE_DEVICES="${PPU_INDEX:?set assigned host index}" ctest --test-dir build-check -R '^pf_wmma_parity$' --output-on-failure
```

For the device tests, first verify that the assigned, idle card's UUID and PCI address match the runtime device. Configure the three PPU variables from the build guide. WMMA requires exactly one visible device and compares its address with `STRATA_EXPECTED_PCI` before allocating memory. An absent or invalid address returns skip code 77. A mismatch fails the test.

```bash
HGGC_VISIBLE_DEVICES="${PPU_UUID:?set assigned UUID}" STRATA_EXPECTED_PCI="${PPU_PCI:?set verified PCI address}" \
  ctest --test-dir build-check --no-tests=error --output-on-failure -R '^(dma_batch_parity|pf_wmma_parity|iq_parity|fusions_parity)$'
```

### Trellis CPU reference

The default llama.cpp checkout lacks three Trellis types. Keep that checkout for the PPU engine. Use a separate CPU build with the agentionai fork for the following tests. The fork defines TQ2_T, TQK6 and TQK7 as 144, 145 and 146. Adding the PPU MMQ sources alone does not provide these CPU types.

```bash
git clone --no-checkout https://github.com/agentionai/llama.cpp.git ../llama-trellis
git -C ../llama-trellis checkout --detach f62fdead0
(
  export HGGC_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
  cmake -S . -B build-trellis -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GGML_DIR="$PWD/../llama-trellis" &&
  cmake --build build-trellis -j 4 --target native_hadamard_test tq_cpu_parity &&
  ctest --test-dir build-trellis --no-tests=error --output-on-failure \
    -R '^(native_hadamard_test|tq_cpu_parity|tq_cpu_parity_avx2)$'
)
```

The Linux recheck used a previously downloaded source archive for this revision (SHA-256 `428829135517dd9ee8b01fdea3bd319f8c23c0ce0f3fcebe43a8384ad8a11caf`). All three cases passed. These tests use small synthetic inputs. They do not measure full-model Trellis inference or AVX-512 performance.

### PLE reference inputs

The IQ3_S pack used for inference stores the key matrix in a different format and at a different offset from the Q2_0 test. Do not pass that pack as the test's dense weights. The following procedure uses the real 28,800,138,432-byte second GGUF shard for table checks and a generated block for the numerical checks. Set `MODEL` as in the build guide. Run on Linux with NumPy and a new output directory.

```bash
export STRATA_PLE_GGUF="$PWD/models/iq3_s/$MODEL-00002-of-00002.gguf"
export PLE_TEST="$PWD/build-check/ple-synthetic"
python3 tools/ple_fixture.py --out "$PLE_TEST"
HGGC_VISIBLE_DEVICES=-1 build-check/ple_parity --check-fixtures \
  --gguf "$STRATA_PLE_GGUF" --pack "$PLE_TEST" \
  --in "$PLE_TEST/ple_in.bin" --out "$PLE_TEST/ple_out.bin"
HGGC_VISIBLE_DEVICES=-1 cmake -S . -B build-check \
  -DSTRATA_PLE_GGUF="$STRATA_PLE_GGUF" -DSTRATA_PLE_PACK="$PLE_TEST" \
  -DSTRATA_PLE_FIXTURE_DIR="$PLE_TEST" -DIQ_FIXTURE_PYTHON="$(command -v python3)"
```

Check the assigned card's UUID, PCI address and idle status before running the device test. The CPU preflight only checks the files. Confirm that CTest reports one passed case, not Disabled or Skipped.

```bash
HGGC_VISIBLE_DEVICES="${PPU_UUID:?set verified single-device UUID}" \
  ctest --test-dir build-check --no-tests=error --output-on-failure -R '^ple_parity$'
```

The generator uses seed 7219. It writes a sparse test-only `dense.bin`, five consecutive inputs and their NumPy references for seven stages. Never use this file for inference. The C++ test also checks the reference against its scalar implementation. In the ZW810E recheck, the largest relative L1 error in the final block output across five positions was 0.003702 (limit 0.01). The largest intermediate error was 0.01158 in the normalized key. The final-output limit does not apply to that intermediate. Truncating the reference output triggered a preflight error before device execution.

The original ggml captures are unavailable. To use other captures, specify their directory and matching dense pack separately. With no fixtures, CMake disables this test.

### Checking the historical records

Run `python3 tools/verify_ppu_records.py` to check the inventory counts and the stored input and output records. This command does not run inference. The [benchmark instructions](benchmarks/README.md) describe replaying the inputs.

If CTest does not list `iq_parity_fixtures`, configure with `-DIQ_FIXTURE_PYTHON=/path/to/python` pointing at an interpreter with NumPy. A missing gguf-py import now fails fixture generation.

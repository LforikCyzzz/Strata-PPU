# Building and testing Strata on the ZW810E

We built the text engine and vision encoder from a separate source directory on Linux x86-64, using HGGC SDK 2.2.1-184ee6, CMake 3.26.5, GCC 10.2.1 and the [llama.cpp version listed here](RELEASE_SCOPE.md). Both programs linked directly to HGGC and acBLAS and ran without NVIDIA’s CUDA runtime or cuBLAS.

## From weights to output

| Test | Result |
|---|---|
| Text engine fresh build | Exited with status 0 |
| Vision encoder fresh build | Exited with status 0 |
| IQ3_S model shards (83.62 GB) | Both sizes and SHA-256 verified |
| CPU model pack rebuild | 1079 tensors, 302 native |
| Tokenizer and chat template | 24 input tokens |
| Single-card text generation | 16 generated tokens, decoded successfully |
| Vision encoder execution | 617 accelerator calculation nodes, 0 CPU calculation nodes and 206 metadata nodes |
| Vision → language engine | red / blue / repeat red produced Red / Blue / Red |

The encoder returned features close to the CPU reference. Cosine similarity was 0.999883527 for the red image and 0.999882948 for the blue image. The host still prepared the images.

The short text test generated 16 tokens at 22.40 tokens/s. We used this single run to check that the model could generate readable text. For repeated measurements with 64 output tokens, see the [benchmark tables](benchmarks/README.md).

## Reproducing the build

The [build guide](BUILD_PPU.md) recommends Python 3.10 or later. The test host had Python 3.9 and the required packages in a private environment. We used a temporary workaround for newline handling in `pathlib` and a separate interpreter with `ctypes` to check the device identity. We installed no system packages.

The tested source tree contained 1,610 files. Its manifest had SHA-256 digest `37166d86f27489cd092ad84a95ea7ac05ebee6bf552819118b4c77bd03ed51d7`. This identifies the snapshot used for the tests, before later documentation edits. Model weights and private logs are excluded.

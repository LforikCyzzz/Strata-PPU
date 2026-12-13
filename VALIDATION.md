# Building and testing Strata on the ZW810E

We built the text engine and vision encoder from a separate source directory on Linux x86-64, using HGGC SDK 2.2.1-184ee6, CMake 3.26.5, GCC 10.2.1 and the [llama.cpp version listed here](RELEASE_SCOPE.md). Both programs linked directly to HGGC and acBLAS and ran without NVIDIA’s CUDA runtime or cuBLAS.

## Build and inference results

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

The host prepared both images before the PPU encoded them. Compared with the CPU reference, the encoded features had a cosine similarity of 0.999883527 for the red image and 0.999882948 for the blue image.

A single run generated 16 tokens at 22.40 tokens/s and confirmed that the token IDs decoded to readable text. For repeated measurements with 64 output tokens, see the [benchmark tables](benchmarks/README.md).

## Reproducing the build

The [build guide](BUILD_PPU.md) recommends Python 3.10 or later. The test host had Python 3.9 and the required packages in a private environment. We used a temporary workaround for newline handling in `pathlib` and a separate interpreter with `ctypes` to check the device identity. We installed no system packages.

The tests used a snapshot of 1,610 source files taken before subsequent documentation edits. The snapshot excludes model weights and private logs.

**SHA-256 of the file manifest**  `37166d86f27489cd092ad84a95ea7ac05ebee6bf552819118b4c77bd03ed51d7`

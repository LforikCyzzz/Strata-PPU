# Independent build and smoke test / 独立构建验证

The release code was rebuilt from a separate source directory on Linux x86-64 with a T-Head ZW810E PPU, HGGC SDK 2.2.1-184ee6, CMake 3.26.5, GCC 10.2.1, and the pinned llama.cpp revision. Both executables linked directly to HGGC/acBLAS libraries; no NVIDIA CUDA runtime or cuBLAS was required.

| Test | Result |
|---|---|
| Text engine fresh build | PASS, exit 0 |
| Vision encoder fresh build | PASS, exit 0 |
| IQ3_S model shards (83.62 GB) | Both sizes and SHA-256 verified |
| CPU model pack rebuild | PASS, 1079 tensors, 302 native |
| Tokenizer and chat template | PASS, 24 input tokens |
| Single-card text smoke | PASS, 16 generated tokens, decoded successfully |
| Vision encoder smoke | PASS, 617 accelerator calculation nodes, 0 CPU calculation nodes; 206 metadata nodes |
| Vision → language engine | PASS, red / blue / repeat red produced Red / Blue / Red |

The visual feature cosine similarity versus CPU reference was 0.999883527 (red) and 0.999882948 (blue). The text smoke recorded 22.40 generated tokens/s in one 16-token window. This is a functional test, not a repeated performance benchmark.

The validation host used Python 3.9 with already available private dependencies and a temporary pathlib newline compatibility shim; the standard deployment instructions target Python 3.10+. The runtime device identity check used a separate interpreter with ctypes. No system packages were installed for this verification.

Validated code snapshot: 1,610 files, manifest SHA-256 37166d86f27489cd092ad84a95ea7ac05ebee6bf552819118b4c77bd03ed51d7; documentation updates after validation do not change engine code. The model weights and internal logs are not included in this source repository. This does not establish performance parity or unlimited coverage of all models and configurations.

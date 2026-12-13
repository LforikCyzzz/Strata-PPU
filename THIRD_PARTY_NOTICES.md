# Third-party notices

- **Strata**: MIT, Copyright (c) 2026 Niko1221 and the Strata contributors. The original [MIT license](LICENSE) remains in the repository root.
- **GGML / llama.cpp**: MIT, copyright of the ggml authors. See third_party/ggml/LICENSE and licenses/llama.cpp-MIT.txt. We adapted GGML code for quantized matrix multiplication and the vision encoder. The source under third_party/ggml-tq cites the relevant agentionai/llama.cpp contributions; retain these attribution headers.
- **Sailify**: Apache License 2.0, Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. Six headers in the `.ppu_compat` directories match Sailify’s source files. Sailify also generated wrappers and stubs specific to this port. The [Sailify license](licenses/Sailify-Apache-2.0.txt) contains the upstream attribution and full Apache-2.0 terms.
- **cmake-hgcc**: Apache License 2.0, Copyright (c) 2023–2026 T-Head (Shanghai) Semiconductor Co., Ltd. The seven modules in `third_party/cmake-hgcc` match the checksums of the tested versions. The directory includes LICENSE and NOTICE. The SDK is distributed separately.
- **Outfit fonts**: SIL Open Font License 1.1. See serve/web/fonts/OFL.txt. Original font files and attribution are retained.
- **T-Head SAIL SDK**: subject to the SDK's separate license agreement and not distributed here. Obtain the SDK independently.

The repository also retains tools and test fixtures from Strata so readers can trace their origin. Their inclusion does not imply support or a security review. Check the individual licenses before redistributing separately installed libraries or tools.

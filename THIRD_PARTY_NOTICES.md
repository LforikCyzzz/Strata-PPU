# Third-party notices

- **Strata**: MIT, Copyright (c) 2026 Niko1221 and the Strata contributors. The original [MIT license](LICENSE) remains in the repository root.
- **GGML / llama.cpp**: MIT, copyright of the ggml authors. See third_party/ggml/LICENSE and licenses/llama.cpp-MIT.txt. We adapted GGML code for quantized matrix multiplication and the vision encoder. The source under third_party/ggml-tq cites the relevant agentionai/llama.cpp contributions; retain these attribution headers.
- **Sailify**: Apache License 2.0, Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. The .ppu_compat directories contain generated wrappers and headers; six direct headers were matched to the tool's source. Sailify generated the project-specific wrappers and stubs for this port. See licenses/Sailify-Apache-2.0.txt for the retained upstream attribution and complete Apache-2.0 terms.
- **cmake-hgcc**: Apache License 2.0, Copyright (c) 2023–2026 T-Head (Shanghai) Semiconductor Co., Ltd. The seven build modules used in validation are included under third_party/cmake-hgcc with LICENSE and NOTICE. Their hashes match the previously tested module snapshot; the SDK itself remains external.
- **Outfit fonts**: SIL Open Font License 1.1. See serve/web/fonts/OFL.txt. Original font files and attribution are retained.
- **T-Head SAIL SDK**: subject to the SDK's separate license agreement and not distributed here. Obtain the SDK independently.

The repository also retains tools and test fixtures from Strata so readers can trace their origin. Their inclusion does not imply support or a security review. Check the individual licenses before redistributing separately installed libraries or tools.

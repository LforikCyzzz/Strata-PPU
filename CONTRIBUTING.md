# Contributing to Strata-PPU

This candidate implements the native HGGC port of the upstream Strata inference engine. Please keep contributions focused on the PPU port. General upstream issues belong in [upstream Strata](https://github.com/Niko1221/Strata).

## Before changing code

- Read [PPU_PORTING.md](PPU_PORTING.md), [BUILD_PPU.md](BUILD_PPU.md), and [RELEASE_SCOPE.md](RELEASE_SCOPE.md).
- Preserve upstream attribution and keep changes to third-party code identifiable.
- Reproduce the issue with the smallest practical test. Distinguish confirmed runtime observations from static analysis.
- Do not execute accelerator tests on devices not allocated to you. Verify identity and availability before running.

## Submit evidence

Explain the problem, the proposed change, the build environment, and the exact tests executed. Include numerical/reference checks and output parity when relevant. Report failed and unrun tests as well as passes. Performance claims should identify the device, SDK, model, cache, input/output lengths, warm-up and repetition counts, and actual dispatch paths; use [benchmark documentation](benchmarks/README.md) for the existing experimental approach.

Remove credentials, private paths, model weights, logs containing private prompts, and personal information before sharing evidence. AI-assisted contributions still require human review and verifiable evidence.

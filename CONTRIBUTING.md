# Contributing to Strata-PPU

Use this repository for changes specific to the PPU port. If you can reproduce the same issue in unmodified Strata, please report it to [Strata](https://github.com/Niko1221/Strata).

## Reproduce the problem

Check the [source map](PPU_PORTING.md), [build instructions](BUILD_PPU.md) and [tested revisions](RELEASE_SCOPE.md). Reduce the problem to a small test case and explain what you expected and what happened. If you found the issue by reading code, say which parts you have been able to test.

Run device tests only on idle hardware assigned to you. Confirm the physical card and runtime mapping first.

## Send a patch

Explain how your change fixes the problem. List the build environment, commands and tests, including any failures or tests you skipped. For numerical changes, include the reference values and the observed differences. For generation changes, compare output token IDs.

For timing results, follow the [benchmark method](benchmarks/README.md). Record the card, SDK, model, cache size, prompt and output lengths, warm-ups, repetitions and kernels that actually ran.

Keep copyright notices and identify changes to third-party files. Review any AI-generated changes yourself and verify the results. Remove credentials, personal details, private paths, model weights and sensitive prompts from attachments and logs.

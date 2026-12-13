# Deploying Strata-PPU safely

The [build tests](VALIDATION.md) cover local text and vision inference. They do not constitute a security audit or certification. The optional server, updater, desktop application and remote clients have not undergone an independent security review for this port.

## Before deployment

Follow the [native build guide](BUILD_PPU.md) instead of the original CUDA installer or updater. Obtain drivers, the SDK and model weights from authorized sources and check the model file digests. Confirm that the runtime selects the physical card allocated to you.

Keep prompts, generated text, logs and configuration private when they contain sensitive information. Before exposing any optional service to a public network, review its security, restrict network access and require authentication.

## Reporting a vulnerability

Please contact the maintainers privately. Include the affected version, environment, steps to reproduce the issue and its impact. Leave credentials and exploit details out of public comments.

For an issue specific to this port, use the repository’s private reporting channel if available. If you need a private contact, ask for one without posting sensitive details. For an issue in the original engine, use [Strata’s private reporting form](https://github.com/Niko1221/Strata/security/advisories/new).

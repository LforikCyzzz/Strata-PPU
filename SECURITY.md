# Security and deployment boundaries

This is a release candidate for native PPU inference. Independent text and vision builds and smoke tests are documented in [VALIDATION.md](VALIDATION.md). The optional upstream server, updater, desktop and remote-client components have not been independently security-audited for this port.

## Deployment precautions

- Follow [BUILD_PPU.md](BUILD_PPU.md). Obtain the SDK, drivers and model weights from authorized sources; verify the model checksums.
- Review the device allocation and runtime mapping before executing accelerator work.
- Treat model inputs, generated text, logs and configuration as potentially sensitive. Do not publish secrets or private content.
- Do not expose optional services to a public network without a separate security review, appropriate authentication and network controls.
- The upstream automatic install/update mechanisms are not the native PPU build route.

## Vulnerability reporting

Report suspected vulnerabilities privately to the maintainers of the relevant repository once a private reporting channel is configured. Include the affected revision, environment, minimal reproducible steps, and impact. Do not disclose secrets or exploit details through public comments. Upstream Strata issues can be reported through its [private reporting channel](https://github.com/Niko1221/Strata/security/advisories/new).

No security certification or exhaustive vulnerability assessment is claimed for this candidate.

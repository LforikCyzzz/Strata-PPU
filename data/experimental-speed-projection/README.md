# Experimental speed projection in Strata

Strata disables this option by default. This directory contains the authors’ JSON settings and scores for the original Qwen3.8-Flash-Next model. The 480 KB control vector named `Qwen3.8-Flash-Next-experimental-speed-projection.gguf` is absent from this checkout.

## Effects on model behavior

The authors describe the vector as a refusal-direction projection. In their 50-request test, the model declined one request with projection enabled and all 50 without it. **This removes a safety behavior and can change responses to ordinary prompts as well.** You are responsible for the resulting output.

Despite the name, the projection adds work. The original Strata measurements reported an extra 0.2–0.4% per token on identical text. Total generation time can change because the model writes different answers. These figures come from the original project’s September 27, 2026 experiment.

## Implementation and provenance

The GGUF control vector stores one unit vector of 2,560 values per layer (`direction.1` through `direction.47`). On each hyper-connection stream, layers 4 through 44 apply `h -= (h . v) v`. The authors’ llama.cpp patches call this operation `--cvec-mode project`.

The original Strata setup and command-line options refer to this feature as `--experimental-speed-projection`. In the original web interface, the Sampling drawer controls it per request. The API accepts `"experimental_speed_projection": false` to disable it.

Strata’s authors renamed the published vector without changing its bytes. It derives from Qwen3.8-Flash-Next activations and is subject to the Qwen Community License 1.0. The vector targets the original model, not Swift 1.5.

# Experimental speed projection in Strata

Experimental speed projection is off by default. For the original Qwen3.8-Flash-Next model, this directory includes the authors’ JSON settings and scores but omits the 480 KB control vector `Qwen3.8-Flash-Next-experimental-speed-projection.gguf`.

## Effects on model behavior

The authors describe the vector as a refusal-direction projection. In their 50-request test, the model declined one request with projection enabled and all 50 without it. **This removes a safety behavior and can change responses to ordinary prompts as well.** You are responsible for the resulting output.

In the original Strata experiment on September 27, 2026, projection increased processing time per token by 0.2–0.4% for identical text. Total generation time also depends on how the projection changes the answer.

## Implementation and provenance

The GGUF control vector stores one unit vector of 2,560 values per layer (`direction.1` through `direction.47`). On each hyper-connection stream, layers 4 through 44 apply `h -= (h . v) v`. The authors’ llama.cpp patches call this operation `--cvec-mode project`.

The original Strata setup and command-line options refer to this feature as `--experimental-speed-projection`. In the original web interface, the Sampling drawer controls it per request. The API accepts `"experimental_speed_projection": false` to disable it.

Strata’s authors renamed the published vector without changing its bytes. It derives from Qwen3.8-Flash-Next activations and is subject to the Qwen Community License 1.0. The vector targets the original model, not Swift 1.5.

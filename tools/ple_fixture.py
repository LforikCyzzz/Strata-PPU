"""Generate synthetic Q2_0 / BF16 block inputs and independent NumPy references.

The sparse dense.bin contains ONLY test regions, never use it for inference.
The PLE table tests separately require the original GGUF table.
"""
import argparse
from pathlib import Path
import re
import struct

import numpy as np


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1] / "src/kernels/ple_oracle_vectors.inc"
    offsets = dict(re.findall(r"(k\w+Offset)\s*=\s*(\d+)ull", source.read_text(encoding="utf8")))
    n, groups, steps, taps, dilation = 2560, 4, 5, 4, 3
    width, eps = groups * n, np.float32(1e-6)
    rng = np.random.default_rng(7219)

    def noise(*shape):
        return rng.standard_normal(shape).astype("<f4")

    codes = rng.integers(0, 4, (width, n // 4), dtype=np.uint8)
    scales = rng.uniform(.005, .02, (width, n // 64)).astype("<f2")
    key = np.empty((width, n), dtype="<f4")
    for shift in range(4):
        key[:, shift::4] = ((codes >> (2 * shift)) & 3).astype("<f4") - 1
    key.reshape(width, -1, 64)[:] *= scales[:, :, None]
    value = noise(n, n) * np.float32(.012)
    value.view("<u4")[:] &= np.uint32(0xffff0000)
    with (root / "dense.bin").open("xb") as f:
        for name, data in (("KeyCodes", codes), ("KeyScales", scales), ("Value", value)):
            f.seek(int(offsets["k" + name + "Offset"]))
            data.tofile(f)

    emb, hidden = noise(steps, n), noise(steps, groups, n)
    nk, nq, nc = [rng.uniform(.6, 1.2, (groups, n)).astype("<f4") for _ in range(3)]
    conv = (noise(groups, n, taps) * .035).astype("<f2").astype("<f4")
    hist = noise(groups, n, (taps - 1) * dilation)
    with (root / "ple_in.bin").open("xb") as f:
        f.write(struct.pack("<5if", n, groups, steps, taps, dilation, eps))
        for x in (emb, hidden, key, value, nk, nq, nc, conv, hist):
            x.tofile(f)

    def norm(x, w):
        mean = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float64).astype("<f4")
        return x * (1 / np.sqrt(mean + eps)) * w

    def project(w):
        return (emb.astype(np.float64) @ w.astype(np.float64).T).astype("<f4")

    k = norm(project(key).reshape(hidden.shape), nk)
    v = project(value)
    score = (k * norm(hidden, nq)).sum(axis=-1, dtype=np.float64).astype("<f4") / np.sqrt(np.float32(n))
    gate = 1 / (1 + np.exp(-np.sign(score) * np.sqrt(np.maximum(abs(score), eps))))
    gated = v[:, None, :] * gate[:, :, None]
    normalized = norm(gated, nc)
    sequence = np.concatenate((hist, normalized.transpose(1, 2, 0)), axis=-1)
    z = np.stack([(sequence[:, :, i:i + taps * dilation:dilation] * conv).sum(axis=-1)
                  for i in range(steps)])
    y = z / (1 + np.exp(-z))
    with (root / "ple_out.bin").open("xb") as f:
        f.write(struct.pack("<3i", n, width, steps))
        for x in (k, v, gate, gated, normalized, y, hidden + gated + y):
            if not np.isfinite(x).all():
                raise ValueError("Non-finite PLE reference")
            x.astype("<f4").tofile(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)

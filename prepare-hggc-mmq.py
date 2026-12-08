"""Prepare the pinned GGML MMQ sources for the HGGC build in a new directory."""

import argparse
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys


FORMATS = ("q2_0", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_nl", "iq4_xs", "q8_0", "q5_0", "q4_k", "q5_k", "q5_1", "q6_k")

PPU_TILE_OVERRIDE = """\
#if defined(COMPAT_WRAPPER_HAS_PPU_SDK)
    static const int requested_tile = [] {
        const char* value = std::getenv("STRATA_PPU_MMQ_TILE_J");
        if (value == nullptr) {
            return 0;
        }
        char* end = nullptr;
        const long tile = std::strtol(value, &end, 10);
        return end != value && *end == '\\0' && tile >= 8 && tile <= 128 && tile % 8 == 0 ? int(tile) : 0;
    }();
    if (requested_tile != 0) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, requested_tile, fallback, cc);
        if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo) {
            J_best = requested_tile;
        }
    }
#endif
"""


def patch_mmq_tile(mmq):
    text = mmq.read_text(encoding="utf-8")
    anchor = "    switch (J_best) {"
    if text.count(anchor) != 1 or PPU_TILE_OVERRIDE in text:
        raise ValueError("Expected an unmodified MMQ tile switch in the converted GGML source")
    mmq.write_text(text.replace(anchor, PPU_TILE_OVERRIDE + anchor), encoding="utf-8")


def prepare(ggml, sailify, destination, trellis_overlay=None):
    upstream = ggml / "src" / "ggml-cuda"
    shared = ggml / "src" / "ggml-common.h"
    sources = [upstream / "quantize.cu"]
    sources.extend(upstream / "template-instances" / ("mmq-instance-" + name + ".cu") for name in FORMATS)
    # Keep relative includes, including headers pulled in by architecture-specific code.
    sources.extend(path for path in upstream.rglob("*") if path.is_file() and path.suffix in {".h", ".hpp", ".cuh", ".inc"})
    missing = [path for path in sources + [shared, sailify] if not path.is_file()]
    if missing:
        raise ValueError("Missing required source: " + str(missing[0]))

    # Record exactly the upstream scheduler region mirrored by Strata pointer-table MMQ.
    mmq_src = (upstream / "mmq.cuh").read_text(encoding="utf-8")
    a = mmq_src.index("static __device__ __forceinline__ void mul_mat_q_process_tile")
    b = mmq_src.index("#define DECL_MMQ_CASE", a)
    scheduler_hash = hashlib.sha256(mmq_src[a:b].encode("utf-8")).hexdigest()
    destination.mkdir()
    (destination / "upstream-mmq-scheduler.sha256").write_text(scheduler_hash + "\n", encoding="ascii")
    gpu = destination / "gpu"
    for path in sources:
        target = gpu / path.relative_to(upstream)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(path), str(target))
    (destination / "shared").mkdir()
    shutil.copyfile(str(shared), str(destination / "shared" / shared.name))
    if trellis_overlay is not None:
        # Use Strata's pinned, anchor-checked upstream overlay rather than inventing TQ layouts.
        required = ["mmq.cuh", "mmq-load-tiles.cuh", "include/ggml.h", "ggml-common-tq.h", "tq_lut_i8.cuh"]
        required += ["template-instances/mmq-instance-" + t + ".cu" for t in ("tq2_t", "tqk6", "tqk7")]
        for rel in required:
            if not (trellis_overlay / rel).is_file():
                raise ValueError("Incomplete Strata trellis overlay: " + rel)
        for path in trellis_overlay.rglob("*"):
            if path.is_file():
                rel = path.relative_to(trellis_overlay)
                target = (destination / "overlay-include" / pathlib.Path(*rel.parts[1:])) if rel.parts[0] == "include" else gpu / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(str(path), str(target))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(sailify), str(destination), "--no-ppu-compat"], env=env, check=True)

    common = gpu / "common.cuh"
    text = common.read_text(encoding="utf-8")
    anchor = "#    define GGML_CUDA_USE_PDL"
    if text.count(anchor) != 1 or text.count(".ptxVersion") != 1:
        raise ValueError("The pinned GGML PDL compatibility anchors changed")
    text = text.replace(anchor, "#    if !defined(COMPAT_WRAPPER_HAS_PPU_SDK)\n" + anchor + "\n#    endif")
    common.write_text(text.replace(".ptxVersion", ".tixVersion"), encoding="utf-8")

    quantize = gpu / "quantize.cu"
    lines = quantize.read_text(encoding="utf-8").splitlines()
    guards = set()
    for i, line in enumerate(lines):
        if not re.search(r"\b__nv_fp4x4_e2m1\b", line):
            continue
        guard = next(j for j in range(i - 1, -1, -1) if lines[j].lstrip().startswith(("#if", "#elif", "#else", "#endif")))
        if lines[guard] != "#if COMPATIBLE_RT_VERSION >= 12080":
            raise ValueError("The pinned GGML FP4 compatibility guards changed")
        guards.add(guard)
    if len(guards) != 3:
        raise ValueError("Expected three native FP4 guards in quantize.cu")
    for guard in guards:
        lines[guard] += " && !defined(COMPAT_WRAPPER_HAS_PPU_SDK)"
    quantize.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Opt-in software NVFP4 activation quantizer: retain the original software rounding branch.
    # The hardware MMA macro remains disabled, so no Blackwell instruction is emitted.
    qtext = quantize.read_text(encoding="utf-8")
    start=qtext.index("static __global__ void quantize_mmq_nvfp4(")
    end=qtext.index("// quantize values in the format", start)
    body=qtext[start:end]
    anchor="#if defined(BLACKWELL_MMA_AVAILABLE)"
    if body.count(anchor)!=1:
        raise ValueError("Unexpected NVFP4 quantizer hardware guard")
    body=body.replace(anchor,anchor+" || defined(STRATA_PPU_W4A4_SOFT)",1)
    body=re.sub(r"#if COMPATIBLE_RT_VERSION >= 12080(?![^\n]*COMPAT_WRAPPER_HAS_PPU_SDK)","#if COMPATIBLE_RT_VERSION >= 12080 && !defined(COMPAT_WRAPPER_HAS_PPU_SDK)",body)
    body=re.sub(r"\bfloat8\b", "ppu_soft_float8", body)
    # The original aligned branch only needs the eight named float fields.
    soft_type="struct alignas(32) ppu_soft_float8 { float x,y,z,w,p,q,r,s; };\n"
    body=body.replace("ggml_cuda_fp32_to_ue4m3(", "ppu_soft_fp32_to_ue4m3(")
    soft_encode="""static __device__ __forceinline__ uint8_t ppu_soft_fp32_to_ue4m3(float x) {
        unsigned best=0;float err=fabsf(x);
        for(unsigned c=1;c<=126;c++){const int e=(c>>3)&15,m=c&7;const float v=ldexpf(e?1.f+m/8.f:m/8.f,e?e-7:-6);const float d=fabsf(x-v);if(d<err||(d==err&&!(c&1))){best=c;err=d;}}
        return uint8_t(best);
    }
    """
    template_start=qtext.rfind("template <bool scatter, bool use_aligned_float8>",0,start)
    if template_start<0: raise ValueError("NVFP4 template anchor missing")
    quantize.write_text(soft_type+qtext[:template_start]+soft_encode+qtext[template_start:start]+body+qtext[end:],encoding="utf-8")
    patch_mmq_tile(gpu / "mmq.cuh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ggml", type=pathlib.Path, help="ggml directory in the pinned llama.cpp checkout")
    parser.add_argument("sailify", type=pathlib.Path, help="path to sailify_cli.py")
    parser.add_argument("--trellis-overlay", type=pathlib.Path, help="output of original strata_ggml_tq_overlay after copying the two companion headers")
    parser.add_argument("destination", type=pathlib.Path, help="new directory for converted sources")
    args = parser.parse_args()
    prepare(args.ggml.resolve(), args.sailify.resolve(), args.destination.resolve(), args.trellis_overlay.resolve() if args.trellis_overlay else None)

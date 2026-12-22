#!/usr/bin/env python3
"""Configure/build the native HGGC release without running the engine."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LLAMA_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"


def require(path, label):
    if not path.exists():
        raise SystemExit(f"Missing {label}: {path}")
    return path


def checked_llama(path):
    require(path / "ggml" / "CMakeLists.txt", "pinned llama.cpp source")
    if (path / ".git").exists():
        rev = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if rev != LLAMA_COMMIT:
            raise SystemExit(f"llama.cpp revision {rev} must be {LLAMA_COMMIT}")
        if subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip():
            raise SystemExit("Use a clean pinned llama.cpp checkout.")
    else:
        print("Archive source: verify the pinned archive SHA-256 before unpacking (see BUILD_PPU.md).")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk", type=Path, required=True)
    p.add_argument("--cmake-hgcc", type=Path, default=ROOT / "third_party/cmake-hgcc", help="CMake module snapshot; defaults to the verified bundled modules.")
    p.add_argument("--llama-dir", type=Path, required=True)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cmake", default="cmake")
    p.add_argument("--configure-only", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print commands; do not create or build anything.")
    p.add_argument("--vision", action="store_true", help="Build the separate vision encoder.")
    p.add_argument("--vision-source-dir", type=Path, help="New directory for the llama.cpp vision overlay.")
    p.add_argument("--tests", action="store_true", help="Enable test targets for the text engine; build them separately.")
    a = p.parse_args()
    if a.tests and a.vision:
        p.error("--tests is only available for the text engine")
    if a.jobs < 1:
        p.error("--jobs must be positive")
    sdk, modules, llama, build = [x.resolve() for x in (a.sdk, a.cmake_hgcc, a.llama_dir, a.build_dir)]
    modules = modules / "cmake/Modules" if (modules / "cmake/Modules").is_dir() else modules
    if build.exists():
        p.error("--build-dir must be a new directory")
    checked_llama(llama)
    require(sdk / "bin/hgcc", "HGCC compiler")
    require(sdk / "targets/x86_64-linux/lib", "SDK runtime directory")
    require(modules / "CMakeDetermineHGCompiler.cmake", "cmake-hgcc module")
    require(modules / "FindHGGCToolkit.cmake", "cmake-hgcc toolkit module")
    if a.vision:
        if not a.vision_source_dir:
            p.error("--vision requires a new --vision-source-dir")
        v = a.vision_source_dir.resolve()
        if v.exists() or v == build or v in build.parents or build in v.parents or llama in v.parents:
            p.error("Vision source and build directories must be new, independent paths.")
        overlay = ROOT / "third_party/vision-hggc-overlay/llama.cpp"
        require(overlay / "tools/mtmd/clip.cpp", "vision overlay")
        if not a.dry_run:
            shutil.copytree(llama, v, ignore=shutil.ignore_patterns(".git", "build", "__pycache__"))
            shutil.copytree(overlay, v, dirs_exist_ok=True)
        llama = v
        source = ROOT / "tools/vision"
        target = "strata-vision"
        opts = ["-DSTRATA_VISION_CUDA=ON", "-DSTRATA_VISION_HIP=OFF",
                "-DSTRATA_VISION_SYCL=OFF", "-DSTRATA_PORTABLE=ON",
                "-DGGML_CUDA_GRAPHS=ON", "-DGGML_CUDA_NCCL=OFF", f"-DLLAMA_DIR={llama}"]
    else:
        source, target = ROOT, "strata"
        mmq = ROOT / "third_party/ppu-mmq"
        require(mmq / "mmq-base-v2/upstream-mmq-scheduler.sha256", "MMQ base")
        require(mmq / "mmq-trellis/gpu", "Trellis MMQ")
        opts = ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_ENABLE_HIP=OFF",
                "-DSTRATA_ENABLE_SYCL=OFF", "-DSTRATA_HIP_GFX906=OFF",
                "-DSTRATA_BUILD_TESTS=" + ("ON" if a.tests else "OFF"), "-DSTRATA_BUILD_CONVERSATION_TESTS=OFF",
                "-DSTRATA_PORTABLE=OFF", "-DSTRATA_NATIVE_EXPERTS=ON",
                "-DSTRATA_PREFILL_MMQ=OFF", "-DSTRATA_MMQ_TAB=ON",
                "-DSTRATA_MMQ_KQUANTS=ON", "-DSTRATA_MMQ_TQ_OVERLAY=ON",
                "-DSTRATA_ORCA_Q4KS_MMQ=ON", "-DSTRATA_Q6K_EXPERTS=ON",
                "-DSTRATA_PPU_W4A4_SOFT=ON", "-DSTRATA_HGGC_FUSED_EXPERTS=ON",
                f"-DSTRATA_GGML_DIR={llama}", f"-DSTRATA_HGGC_MMQ_BASE_DIR={mmq/'mmq-base-v2'}",
                f"-DSTRATA_HGGC_MMQ_DIR={mmq/'mmq-trellis'}"]
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "PPU_VISIBLE_DEVICES", "LD_PRELOAD")}
    env.update(PPU_SDK=str(sdk), PPU_HOME=str(sdk), PPU_PATH=str(sdk),
               PATH=str(sdk / "bin") + os.pathsep + env.get("PATH", ""),
               LD_LIBRARY_PATH=str(sdk / "targets/x86_64-linux/lib"), HGGC_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    cmds = [[a.cmake, "-S", str(source), "-B", str(build), "-G", "Unix Makefiles",
             "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_HG_COMPILER={sdk/'bin/hgcc'}",
             f"-DCMAKE_MODULE_PATH={modules}", "-DCMAKE_HG_FLAGS=-std=c++17",
             "-DCMAKE_HG_ARCHITECTURES=", *opts]]
    if not a.configure_only:
        cmds.append([a.cmake, "--build", str(build), "--target", target, "-j", str(a.jobs)])
    for cmd in cmds:
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, env=env, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())



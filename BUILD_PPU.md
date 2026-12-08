# Native PPU build and quick start / 原生 PPU 构建与部署

> Release candidate. These instructions reproduce the configuration used in the validated native build; the extracted release code has passed an independent native build and IQ3_S text/vision smoke test (see VALIDATION.md). The commands target Linux x86-64, not the container CUDA compatibility layer.

## 1. 环境与依赖

| 组件 | 已验证或指定版本 |
|---|---|
| PPU | Alibaba T-Head ZW810E，单张约96 GiB |
| SDK | HGGC / SAIL SDK 2.2.1-184ee6（独立获取，需符合其授权） |
| 编译器 | SDK hgcc；宿主 GCC/G++ 10.2.1 |
| CMake | 3.26.5；原工程最低3.24 |
| 生成器 | Unix Makefiles（make） |
| Python | 3.10+，用于模型准备/分词；建议独立虚拟环境 |
| llama.cpp | 3cf03257f219afbe7334045ff7c6a06ac68c627d |
| cmake-hgcc | 版本1.0.0模块；已打包实际编译所用七个 Apache-2.0 CMake 模块及 LICENSE、NOTICE，九个文件与服务器逐字节一致 |

SDK、驱动、模型不在本仓库内。安装官方 SDK 后确认 hgcc、ppu-llc、llvm-irformatter 和相关运行库存在。不要用上游 setup.py 自动选择 CUDA 安装或下载预编译 NVIDIA 引擎；本教程显式选择原生构建。

## 2. 获取第三方依赖

从项目根目录执行以下示例（路径由实际安装位置替换）：

```bash
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp-pinned
git -C ../llama.cpp-pinned checkout --detach 3cf03257f219afbe7334045ff7c6a06ac68c627d
(cd third_party/cmake-hgcc && sha256sum -c SHA256SUMS)
```

若使用已有固定源码归档，之前验收所用 llama.cpp.tar.gz 的 SHA256 是 e3a73c19e7e426700f9330166e24c02099240ca7bde240ba928dcda08371d212。此哈希对应工程历史归档，不是 GitHub 重新打包的任意 tar.gz；其他归档需独立确认提交。MMQ 两套转换源码已位于本仓库，无需在初次构建时再运行 Sailify。

## 3. 原生引擎构建

```bash
export PPU_SDK=/path/to/PPU_SDK
export PPU_HOME="$PPU_SDK"
export PPU_PATH="$PPU_SDK"
export PATH="$PPU_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$PPU_SDK/targets/x86_64-linux/lib"
python3 tools/build_ppu.py \
  --sdk "$PPU_SDK" --cmake-hgcc third_party/cmake-hgcc \
  --llama-dir ../llama.cpp-pinned --build-dir build-ppu \
  --jobs 4 --dry-run
# 核对已打印命令后去掉 --dry-run。
python3 tools/build_ppu.py \
  --sdk "$PPU_SDK" --cmake-hgcc third_party/cmake-hgcc \
  --llama-dir ../llama.cpp-pinned --build-dir build-ppu --jobs 4
```

脚本只允许新建构建目录，打印实际命令，屏蔽构建进程可见设备（HGGC_VISIBLE_DEVICES=-1），不运行推理或测试。--configure-only 只配置，后续可在相同 SDK 环境中运行 cmake --build build-ppu --target strata -j4；无需对同一目录重新配置。构建使用 HG 编译 .cu 和 C++17，链接 HGGC，保留批量DMA、MMQ、WMMA、融合等功能源码。STRATA_ENABLE_CUDA=ON 在该移植 CMake 中实际选择 HGGC；不表示链接 NVIDIA CUDA。

展开的核心配置如下：

```bash
export HGGC_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
cmake -S . -B build-ppu -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HG_COMPILER="$PPU_SDK/bin/hgcc" \
  -DCMAKE_MODULE_PATH="$(realpath third_party/cmake-hgcc/cmake/Modules)" \
  -DCMAKE_HG_FLAGS=-std=c++17 -DCMAKE_HG_ARCHITECTURES= \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_ENABLE_SYCL=OFF \
  -DSTRATA_HIP_GFX906=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
  -DSTRATA_PORTABLE=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PREFILL_MMQ=OFF \
  -DSTRATA_MMQ_TAB=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_MMQ_TQ_OVERLAY=ON \
  -DSTRATA_ORCA_Q4KS_MMQ=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_PPU_W4A4_SOFT=ON \
  -DSTRATA_HGGC_FUSED_EXPERTS=ON \
  -DSTRATA_GGML_DIR="$(realpath ../llama.cpp-pinned)" \
  -DSTRATA_HGGC_MMQ_BASE_DIR="$PWD/third_party/ppu-mmq/mmq-base-v2" \
  -DSTRATA_HGGC_MMQ_DIR="$PWD/third_party/ppu-mmq/mmq-trellis"
cmake --build build-ppu --target strata -j4
```

直接执行展开命令时也要在只允许离线编译的环境中屏蔽设备。构建后用 sha256sum、ldd 或 readelf -d 检查 build-ppu/strata；应依赖 libhggcrt、libhggc、libacblas，不应依赖 NVIDIA libcudart/cuBLAS。新编译二进制哈希可因工具链与路径不同变化，不要求与历史二进制哈希一致。

## 4. 获取模型与 CPU 预处理

样例为原版固定的 Qwen3.8-Flash-Next IQ3_S 双分片。来源及文件哈希来自固定版 setup.py；使用前确认模型自身许可和访问条件。源仓库：
https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S

| 分片 | 字节数 | SHA256 |
|---|---:|---|
| 00001 | 54817524224 | 4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3 |
| 00002 | 28800138432 | 316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113 |

两文件合计83.62 GB（十进制），另预留 pack、编译目录和模型缓存空间。两分片须同一目录。以下命令仅为用户主动获取的示例，发布源码不包含模型。

```bash
mkdir -p models/iq3_s
MODEL=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S
BASE=https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S
for shard in 00001 00002; do
  name="$MODEL-$shard-of-00002.gguf"
  curl -fL -C - "$BASE/$name" -o "models/iq3_s/$name"
done
python3 tools/verify_iq3s_model.py models/iq3_s
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/iq_pack.py --gguf "models/iq3_s/$MODEL-00001-of-00002.gguf" --out packs/iq3_s
```

iq_pack 会读取全部分片，生成 dense.bin、index.txt、native_experts.txt、tokenizer 等。默认直接从 GGUF 读取专家，不复制整个模型；没有需要时不要添加 --experts-bin 或 --compat-bf16。若复用已校验的 pack，确认其来自同一模型分片。可选 expert-profile 用于缓存热启动；严格复现历史实验需从同一固定 Strata 原版取得 data/expert-profile.bin 并指定，历史哈希 8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf。它未随本候选发布。

## 5. 首次单卡推理

### 5.1 生成输入（CPU）
```bash
mkdir -p runs
python tools/ppu_text_prompt.py \
  --gguf "models/iq3_s/$MODEL-00001-of-00002.gguf" --pack packs/iq3_s \
  --prompt "Please answer in one short sentence: what is Strata?" \
  --tokens-out runs/input.tokens
```

### 5.2 设备选择

只有管理员明确分配、且当前空闲的卡可以使用。先使用宿主 PPU-SMI 查询自己的设备索引、UUID、PCI 地址、显存及计算进程；容器/运行时编号与宿主物理编号可能不同。下面三个变量必须由实际核验结果填写，不使用本项目测试机上的固定编号。脚本在启动前双次确认空闲和物理映射，再设置 HGGC_VISIBLE_DEVICES 为单一 UUID，用运行时确认仅逻辑0且 PCI 一致。任何不匹配都停止。该模型固定缓存请求15000，实际约37 GiB专家缓存；空闲至少40 GiB只是门槛，仍需满足全部运行内存和显存条件。建议使用已验证的96 GiB卡。

```bash
export PPU_INDEX="REPLACE_WITH_ASSIGNED_HOST_INDEX"
export PPU_UUID="REPLACE_WITH_VERIFIED_GPU_UUID"
export PPU_PCI="REPLACE_WITH_VERIFIED_PCI_ADDRESS"
python tools/run_ppu_smoke.py \
  --sdk "$PPU_SDK" --engine build-ppu/strata \
  --pack packs/iq3_s --native "models/iq3_s/$MODEL-00001-of-00002.gguf" \
  --ple-gguf "models/iq3_s/$MODEL-00002-of-00002.gguf" \
  --tokens-file runs/input.tokens --log-dir runs/smoke-01 \
  --physical-index "$PPU_INDEX" --uuid "$PPU_UUID" --pci "$PPU_PCI" --dry-run
# 确认命令及设备范围后去掉 --dry-run；可选添加 --expert-profile /path/to/expert-profile.bin。
```

实际引擎参数包括 --max-context 4096 --max-new 16 --expert-cache 15000 --vram-reserve-mib 4096 --prefill 64 --spec 2 --greedy --stats。不会开启真实 MTP 或视觉。若用于脚本的 Python 缺少 ctypes，可通过 --identity-python 指定另一可用 Python（仅用于只读运行时身份检查）。不要给引擎再传 --gpu，因为在该版本中它会覆盖 UUID 可见性。保存命令、设备状态、stdout、stderr、退出码和全程耗时。首次仅短文本，不做长期服务或性能测试。

### 5.3 解码结果
```bash
python tools/ppu_text_prompt.py \
  --gguf "models/iq3_s/$MODEL-00001-of-00002.gguf" --pack packs/iq3_s \
  --decode runs/smoke-01/stdout.log
```
日志应有 output token IDs、prefill/decode 计时、退出0。输出文本取决于实际模型与输入，不保证逐词复现不同实验提示。

## 6. 可选视觉构建（独立）

```bash
python3 tools/build_ppu.py --sdk "$PPU_SDK" --cmake-hgcc third_party/cmake-hgcc \
  --llama-dir ../llama.cpp-pinned --vision \
  --vision-source-dir ../llama.cpp-vision-ppu --build-dir build-vision-ppu --jobs 4
```

脚本复制干净的 llama.cpp 到新目录，叠加 third_party/vision-hggc-overlay/llama.cpp（包含 GPU backend、clip.cpp），构建 strata-vision，保留原始 checkout。实际运行需单独获取并核验视觉 projector，并采用原版视觉协议。视觉与 MTP、多卡、全部量化格式的详细运行范例将在独立构建验收及 README 中进一步补充。初次文本验收不启动它们。

## 7. 常见问题

- HG 编译器不可用：检查 SDK 版本、bin 路径、模块目录、C++17参数和工具链。
- 找不到 MMQ 源：确认两套 third_party/ppu-mmq 目录仍完整，且 STRATA_GGML_DIR 对应固定 commit。
- 模型 pack 失败：核对两分片字节数与 SHA256、Python依赖和磁盘空间，勿混用不同量化权重。
- 运行时映射无法确认、显存不足或已有进程：停止，不自动选择其他卡。
- 运行库缺失：检查 LD_LIBRARY_PATH 与 SDK 文件，不用 CUDA 兼容库替代。
- 退出非零：检查保存的 stderr、result.json，不自动重试。





# Native PPU build and quick start / 原生 PPU 构建与部署

本指南介绍如何在 Linux x86-64 宿主机上编译 Strata，并用一段短文本检查模型能否生成回答。视觉编码器可单独编译，测试结果见[独立构建记录](VALIDATION.md)。

## 1. 环境与依赖

| 组件 | 已验证或指定版本 |
|---|---|
| PPU | Alibaba T-Head ZW810E，单卡约 96 GiB |
| SDK | HGGC / SAIL SDK 2.2.1-184ee6（独立获取，需符合其授权） |
| 编译器 | SDK hgcc；宿主 GCC/G++ 10.2.1 |
| CMake | 3.26.5；原版最低要求为 3.24 |
| 生成器 | Unix Makefiles（make） |
| Python | 3.10+，用于模型准备/分词；建议独立虚拟环境 |
| llama.cpp | [测试所用的源码版本](https://github.com/ggml-org/llama.cpp/commit/3cf03257f219afbe7334045ff7c6a06ac68c627d)，第 2 节给出了下载命令 |
| cmake-hgcc | 1.0.0，仓库包含测试所用的 7 个模块及 LICENSE、NOTICE，可用下方命令校验 |

请先从授权渠道获取 SDK、驱动和模型权重。安装后检查 SDK 中是否包含 `hgcc`、`ppu-llc`、`llvm-irformatter` 和运行库。原版 `setup.py` 的自动安装流程可能选择 CUDA 或下载 NVIDIA 预编译程序，请使用第 3 节的构建脚本。

## 2. 获取第三方依赖

以下命令均在仓库根目录执行。请将示例中的 SDK 路径换成实际安装位置。

```bash
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp-pinned
git -C ../llama.cpp-pinned checkout --detach 3cf03257f219afbe7334045ff7c6a06ac68c627d
(cd third_party/cmake-hgcc && sha256sum -c SHA256SUMS)
```

仓库已经包含转换好的两套 MMQ 源码，首次编译无需再运行 Sailify。若用压缩包代替 Git 下载，请核对源码版本。同一版本重新打包后，文件校验值也可能改变。本次测试所用 `llama.cpp.tar.gz` 的 SHA-256 为 `e3a73c19e7e426700f9330166e24c02099240ca7bde240ba928dcda08371d212`。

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

默认只构建推理引擎。要复核结果，请按[测试说明](VALIDATION.md#test-inventory)另建测试目录。以下两项还需要准备数据或单独编译。

- [PLE 测试](VALIDATION.md#ple-reference-inputs)用第二个模型分片核对查找表。运行 `python3 tools/ple_fixture.py --out build-check/ple-synthetic` 可生成计算模块的测试权重、输入和参考输出。生成的 `dense.bin` 仅用于测试，不能覆盖推理模型包中的同名文件。
- [Trellis 测试](VALIDATION.md#trellis-cpu-reference)需要单独的 CPU 参考库。请在另一个目录检出 `agentionai/llama.cpp` 的 `f62fdead0` 版本，保留原生引擎使用的 llama.cpp。

构建脚本要求使用新目录。脚本打印编译命令后，通过 `HGGC_VISIBLE_DEVICES=-1` 隐藏设备，编译期间不执行推理或测试。若仅需生成构建文件，可添加 `--configure-only`，随后在相同环境中执行 `cmake --build build-ppu --target strata -j4`。

构建配置沿用原版选项名 `STRATA_ENABLE_CUDA=ON`。启用该选项后，CMake 使用 HG 编译 .cu 文件并链接 HGGC。主机代码使用 C++17，批量 DMA、MMQ、WMMA 和融合算子的代码随源码提供。

若需要手动配置 CMake，可在新的构建目录中使用以下命令。已经用脚本编译完成的读者可以跳到第 4 节。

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

手动编译期间需保持加速设备不可见。编译完成后，使用 `ldd build-ppu/strata` 或 `readelf -d build-ppu/strata` 检查动态库依赖，确认程序链接了 `libhggcrt`、`libhggc` 和 `libacblas`，且不依赖 NVIDIA 的 `libcudart` 或 cuBLAS。

如需记录本次构建的二进制文件校验值，可使用 `sha256sum`。即使源码相同，编译工具版本或安装路径的差异也可能改变校验值。

## 4. 获取模型与 CPU 预处理

示例使用 Qwen3.8-Flash-Next IQ3_S。下载地址和校验值取自原版 `setup.py`，请先在模型页面确认许可和访问条件。
https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S

| 分片 | 字节数 | SHA256 |
|---|---:|---|
| 00001 | 54817524224 | 4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3 |
| 00002 | 28800138432 | 316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113 |

两个分片共 83.62 GB，必须保存在同一目录。请为权重打包、编译和模型缓存另留磁盘空间。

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

`iq_pack` 读取两个分片，生成 `dense.bin`、`index.txt`、`native_experts.txt` 和分词器等文件。引擎默认从 GGUF 读取专家权重，因此无需再复制整个模型。常规打包请省略 `--experts-bin` 和 `--compat-bf16`。复用已有文件时，请确认它们来自相同的分片。

本指南的 IQ3_S 模型在解码时需要用专家画像建立驻留表，缺少画像时引擎会退出。请从[本次移植所用的 Strata 版本](https://github.com/Niko1221/Strata/commit/9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4)取得 `data/expert-profile.bin`，在本地保留相同的相对路径，并通过 `--expert-profile` 指定路径。该文件未随仓库提供。下载后先校验文件。

```bash
echo '8f59b4aa8873209dff11c11e37bcda9529a1335b724a1afeea37bf6388975baf  data/expert-profile.bin' | sha256sum -c -
```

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

用 PPU-SMI 确认分配给自己的物理卡号，填入下方的 `PPU_INDEX`。脚本会读取这张卡的 UUID 和 PCI 地址，再核对 HGGC 是否只看得到一张卡、逻辑卡 0 的 PCI 地址是否与选定的物理卡一致。如果编号映射不一致或卡被占用，脚本会在推理前退出。使用 `--dry-run` 时只打印命令，不检查设备。

本例使用显存容量为 96 GiB 的 PPU。将 `--expert-cache` 设为 15000 时，专家缓存实际占用约 37 GiB 显存。启动脚本要求设备至少有 40 GiB 空闲显存，部署时还需为模型加载和推理预留显存及主机内存。

```bash
export PPU_INDEX="REPLACE_WITH_ASSIGNED_HOST_INDEX"
HGGC_VISIBLE_DEVICES="$PPU_INDEX" python tools/run_ppu_smoke.py \
  --sdk "$PPU_SDK" --engine build-ppu/strata \
  --pack packs/iq3_s --native "models/iq3_s/$MODEL-00001-of-00002.gguf" \
  --ple-gguf "models/iq3_s/$MODEL-00002-of-00002.gguf" \
  --expert-profile data/expert-profile.bin \
  --tokens-file runs/input.tokens --log-dir runs/smoke-01 \
  --dry-run
# 确认命令及设备范围后去掉 --dry-run。
```

如需按 UUID 选卡，先根据 PPU-SMI 的输出填写以下变量，将上述命令中的 `HGGC_VISIBLE_DEVICES="$PPU_INDEX"` 改为 `HGGC_VISIBLE_DEVICES="$PPU_UUID"`，并追加 `--physical-index "$PPU_INDEX" --uuid "$PPU_UUID" --pci "$PPU_PCI"`。

```bash
export PPU_UUID="REPLACE_WITH_VERIFIED_GPU_UUID"
# 四位域号和前补四个零的八位域号均可，例如 0000:24:00.0 和 00000000:24:00.0。
export PPU_PCI="REPLACE_WITH_VERIFIED_PCI_ADDRESS"
```

脚本执行一次短文本推理，参数为 `--max-context 4096 --max-new 16 --expert-cache 15000 --vram-reserve-mib 4096 --prefill 64 --spec 2 --greedy --stats`。本例不加载 MTP 附加权重或视觉模块，也不启动服务。脚本会保存命令、设备状态、标准输出、错误日志、退出码和进程耗时。

请勿额外传入 `--gpu`，该参数会覆盖 HGGC_VISIBLE_DEVICES 设置的可见范围。如果当前 Python 缺少 `ctypes`，可用 `--identity-python` 指定另一个解释器，仅用于核对设备身份。

### 5.3 解码结果
```bash
python tools/ppu_text_prompt.py \
  --gguf "models/iq3_s/$MODEL-00001-of-00002.gguf" --pack packs/iq3_s \
  --decode runs/smoke-01/stdout.log
```
退出码为 0 后，核对日志中的输出 token 编号、预填充时间和解码时间，并用上述命令将编号还原为文本，检查回答是否与提示词相符。

## 6. 可选视觉构建（独立）

```bash
python3 tools/build_ppu.py --sdk "$PPU_SDK" --cmake-hgcc third_party/cmake-hgcc \
  --llama-dir ../llama.cpp-pinned --vision \
  --vision-source-dir ../llama.cpp-vision-ppu --build-dir build-vision-ppu --jobs 4
```

脚本将 llama.cpp 复制到新目录，再用 `third_party/vision-hggc-overlay/llama.cpp` 中的后端和 `clip.cpp` 编译 `strata-vision`，原始源码保持不变。要运行图像推理，还需单独取得并校验视觉投影权重，按原版视觉协议传入图像。第 5 节的文本示例不会启动视觉编码器。

## 7. 常见问题

- 设备版本信息：原生版 strata-device 显示的 13000 是 CUDA 接口兼容值。实际驱动版本请查看 PPU-SMI，运行库版本请核对所加载的 HGGC 库及其安装包。
- HG 编译器不可用：检查 SDK 版本、bin 路径、模块目录、C++17 参数和工具链。
- 找不到 MMQ 源：确认两套 third_party/ppu-mmq 目录仍完整，且 STRATA_GGML_DIR 对应第 2 节指定的源码版本。
- 模型 pack 失败：核对两分片字节数与 SHA256、Python 依赖和磁盘空间，勿混用不同量化权重。
- 运行时映射无法确认、显存不足或已有进程：停止，不自动选择其他卡。
- 运行库缺失：检查 LD_LIBRARY_PATH 与 SDK 文件，不用 CUDA 兼容库替代。
- 退出非零：检查保存的 stderr、result.json，不自动重试。

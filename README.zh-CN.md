# Strata-PPU

[English](README.md) | 简体中文

Strata-PPU 让 [Strata](https://github.com/Niko1221/Strata) 在平头哥 ZW810E 上直接运行。你可以在 Linux 宿主机上直接编译引擎，沿用原有的模型文件和专家缓存策略生成文本、处理图像，无需启动 CUDA 兼容容器。

首次部署请看[编译与运行指南](BUILD_PPU.md)。如果想了解移植过程，可以先读[技术报告](TECHNICAL_REPORT.zh-CN.md)，再按[源码改动清单](PPU_PORTING.md)查找具体实现。

## 从容器到宿主机

我们先在容器里使用平头哥提供的 CUDA 兼容工具链，保留 Strata 的 CUDA 接口，只调整了编译配置和少量调用。千问模型在单张 PPU 上生成回答后，我们开始把引擎移到宿主机上。

这个仓库提供的是宿主机版源码。Sailify 和 cmake-hgcc 帮我们转换了常用接口和构建配置。其余工作主要集中在三处。

- 编译和运行时，CMake 调用 HG 编译器，程序直接使用 HGGC 管理显存和执行流，调用 acBLAS 完成矩阵运算。
- 计算专家输出时，我们改写了量化矩阵乘法（MMQ）、分块矩阵运算（WMMA）和融合算子，逐项检查舍入和累加顺序对结果的影响。
- 调入专家权重时，引擎可以用 `hggcMemcpyBatchAsync` 批量提交复制任务。对于有先后依赖的内核，我们用设备信号控制何时可以提前加载权重、何时可以读取前一步的结果。

## 单卡推理结果

两组实验都使用 Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S，每次生成 64 个 token。每种配置预热一次，随后测量三次，表中列出中位数。预填充表示处理输入的速度，解码表示生成回答的速度。

### 容器内的专家缓存实验

| 专家缓存 | 输入 token 数 | 预填充（token/s） | 解码（token/s） |
|---|---:|---:|---:|
| 固定 37.19 GiB | 97 | 104.63 | 34.93 |
| 固定 37.19 GiB | 539 | 180.52 | 34.17 |
| 固定 37.19 GiB | 2089 | 199.75 | 34.12 |
| 自动 46.84 GiB | 97 | 102.48 | 44.31 |
| 自动 46.84 GiB | 539 | 174.36 | 43.07 |
| 自动 46.84 GiB | 2089 | 191.90 | 42.06 |

### 容器外原生适配

专家缓存固定为 19,523 个槽位（37.19 GiB），每块最多处理 64 个输入 token。计算耗时仅包括预填充和解码。

| 输入 token 数 | 预填充（token/s） | 解码（token/s） | 计算耗时（s） |
|---:|---:|---:|---:|
| 97 | 54.69 | 25.40 | 4.262 |
| 539 | 142.97 | 25.48 | 6.275 |
| 2089 | 172.74 | 25.57 | 14.591 |

输入 2089 个 token 时，我们把每次预填充处理的上限从 64 个 token 调到 2048 个。处理同一段输入，预填充速度从 172.74 提高到 450.73 token/s，增幅为 160.93%。解码速度略有下降，从 25.57 降到 25.02 token/s。两个阶段的合计耗时仍从 14.591 秒缩短到 7.185 秒，降幅为 50.76%。两种设置下生成的 64 个 token 逐一相同。

[实验记录](benchmarks/README.md)还列出了首个 token 的等待时间、整个进程的耗时和每轮测量结果。

## 编译与运行

测试使用 Linux x86-64、ZW810E、HGGC SDK 2.2.1-184ee6、GCC 10.2.1 和 CMake 3.26.5。建议使用 Python 3.10 或更高版本。两个模型分片共占 83.62 GB，编译和打包还需额外空间。请按各自许可另行获取 SDK、驱动和模型权重。

安装 SDK 后，在仓库根目录执行以下命令。

```bash
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp-pinned
git -C ../llama.cpp-pinned checkout --detach 3cf03257f219afbe7334045ff7c6a06ac68c627d

export PPU_SDK=/path/to/PPU_SDK
export PPU_HOME="$PPU_SDK"
export PPU_PATH="$PPU_SDK"
export PATH="$PPU_SDK/bin:$PATH"
export LD_LIBRARY_PATH="$PPU_SDK/targets/x86_64-linux/lib"

python3 tools/build_ppu.py \
  --sdk "$PPU_SDK" --cmake-hgcc third_party/cmake-hgcc \
  --llama-dir ../llama.cpp-pinned --build-dir build-ppu --jobs 4 --dry-run
# 核对配置后，去掉 --dry-run 正式构建。
```

构建脚本会新建目录，并在编译期间隐藏加速卡。请按[部署指南](BUILD_PPU.md)校验模型、打包权重并准备输入，再确认运行时编号对应分配给你的空闲物理卡。原版的 CUDA 自动安装脚本不适用于此处的原生构建。

## 已测试的功能

我们在 Linux 上重新编译了文本引擎和视觉编码器，验证了原版测试中适用的 130 项，涉及计算图、缓存调整、双卡推理、批处理和多 token 预测等。桌面应用及其他平台未做同样的测试。

[测试记录](VALIDATION.md)区分了完整模型和小样例。例如，IQ3_S 使用完整权重生成了文字，NVFP4 和 Trellis/Gyro 则只检查了小样例的计算结果。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [src/](src/)、[include/](include/) | 原生推理引擎和计算算子 |
| [cmake/](cmake/)、[third_party/](third_party/) | 原生构建配置与已准备的第三方依赖 |
| [tests/](tests/) | 正确性检测 |
| [tools/](tools/) | 构建、模型校验与首次推理工具 |
| [benchmarks/](benchmarks/) | 实验数据和统计结果 |
| [BUILD_PPU.md](BUILD_PPU.md) | 编译与部署指南 |
| [PPU_PORTING.md](PPU_PORTING.md) | 原生适配技术说明 |
| [RELEASE_SCOPE.md](RELEASE_SCOPE.md) | 源码及发布范围 |

## 致谢与许可

感谢 Niko1221 和其他贡献者开源 Strata。我们沿用了[原版引擎的推理算法](https://github.com/Niko1221/Strata/commit/9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4)，将其中调用 CUDA 的部分改为使用平头哥 PPU 的原生接口。

[项目许可证](LICENSE)保留了原作者的版权声明。若要分发修改后的代码，请一并查阅[第三方组件说明](THIRD_PARTY_NOTICES.md)和[各组件的许可条款](licenses/)。

提交改动请参阅[贡献指南](CONTRIBUTING.md)，报告安全问题请使用[安全说明](SECURITY.md)中的私下联系渠道。

# Strata-PPU

[English](README.md) | 简体中文

Strata-PPU 是 [Strata](https://github.com/Niko1221/Strata) 推理引擎在平头哥 ZW810E 上的原生实现，保留原有的模型格式和专家缓存策略，支持在 Linux 宿主机上直接编译、运行文本引擎和视觉编码器。

[编译与运行指南](BUILD_PPU.md)列出部署步骤，[技术报告](TECHNICAL_REPORT.zh-CN.md)介绍移植方法及实验结果，各模块的实现位置见[源码改动清单](PPU_PORTING.md)。

## 从容器到宿主机

容器版采用平头哥提供的 CUDA 兼容工具链，保留原版 CUDA 接口，仅调整编译配置和部分函数调用，即可在单张 PPU 上完成千问模型推理。

本仓库提供宿主机原生版源码。移植过程中，Sailify 用于转换 CUDA 接口和头文件，cmake-hgcc 为 CMake 提供 HG 语言支持。

- CMake 调用 HG 编译器编译内核，HGGC 负责管理显存和执行流，acBLAS 负责矩阵运算。
- 对量化矩阵乘法（MMQ）、分块矩阵运算（WMMA）和专家融合算子，逐项比对 PPU 计算结果与参考值，重点检查舍入方式和累加顺序对精度的影响。
- 引擎通过 `hggcMemcpyBatchAsync` 批量传输专家权重。后续内核接到启动信号即可提前加载权重，收到完成信号后才读取前一内核的计算结果。

## 单卡推理结果

两组实验均使用 Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S，每次生成 64 个 token。各配置预热一次后测量三次，表中列出中位数。预填充和解码两列分别表示每秒处理的输入 token 数和生成的输出 token 数。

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

专家缓存容量固定为 37.19 GiB，可容纳 19,523 个专家权重块。下表各组实验的预填充分块上限均为 64 个 token，计算耗时仅包括预填充和解码。

| 输入 token 数 | 预填充（token/s） | 解码（token/s） | 计算耗时（s） |
|---:|---:|---:|---:|
| 97 | 54.69 | 25.40 | 4.262 |
| 539 | 142.97 | 25.48 | 6.275 |
| 2089 | 172.74 | 25.57 | 14.591 |

对于同一段 2089 个 token 的输入，预填充分块上限从 64 个 token 增至 2048 个后，预填充速度从 172.74 提高至 450.73 token/s，增幅为 160.93%。尽管解码速度从 25.57 略降至 25.02 token/s，两个阶段的合计耗时仍从 14.591 秒缩短至 7.185 秒，降幅为 50.76%。本次实验中，两种分块配置的 8 轮输出（含预热）逐个 token 相同。可下载[原始输入和输出](benchmarks/tokens/)并按[实验步骤](benchmarks/README.md#native-replay)复核。即使采用贪心解码，重新运行时也可能产生不同结果。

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

构建脚本在新目录中编译引擎，编译期间隐藏加速卡。模型校验、权重打包和输入准备步骤见[部署指南](BUILD_PPU.md)。运行前需确认运行时编号对应已分配且空闲的物理卡。原版 CUDA 自动安装脚本不适用于原生构建。

## 已测试的功能

文本引擎和视觉编码器均已在 Linux 下独立编译。[历史验收清单](benchmarks/validation_inventory.csv)共 146 项，其中 130 项验证了可用的实现路径，涵盖计算图、缓存调整、双卡推理、批处理和多 token 预测等功能，未涉及桌面应用及其他平台。部分验证使用了合成数据或单独的参考库。[测试说明](VALIDATION.md#test-inventory)列出了复核条件。

[测试记录](VALIDATION.md)列出了完整 IQ3_S 模型的文本推理测试结果。NVFP4 和 Trellis/Gyro 等格式仅使用小规模样例核对了数值精度。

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

感谢西安建筑科技大学[计算机与信息工程学院](https://jsjxy.xauat.edu.cn/xygk/xyjs.htm)和[网络与信息化管理处](https://nic.xauat.edu.cn/bmgk/bmjs.htm)对本项目的支持。从前期的实验环境搭建到后续的模型部署与性能测试，两部门在算力资源协调、软硬件环境配置及技术支持等方面给予了我们诸多帮助，使我们得以在国产算力平台上开展 Strata 推理引擎的移植与优化工作。

Strata 由 Niko1221 和其他贡献者开发并开源。Strata-PPU 沿用[原版引擎的推理算法](https://github.com/Niko1221/Strata/commit/9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4)，将原有 CUDA 调用改为平头哥 PPU 的原生接口。

[项目许可证](LICENSE)保留了原作者的版权声明。若要分发修改后的代码，请一并查阅[第三方组件说明](THIRD_PARTY_NOTICES.md)和[各组件的许可条款](licenses/)。

提交改动请参阅[贡献指南](CONTRIBUTING.md)，报告安全问题请使用[安全说明](SECURITY.md)中的私下联系渠道。

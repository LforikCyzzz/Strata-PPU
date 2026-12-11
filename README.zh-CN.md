# Strata-PPU

**面向平头哥 PPU ZW810E 的 Strata MoE 大模型推理引擎原生 HGGC 适配。**

[English](README.md) | 简体中文

Strata-PPU 基于开源 [Strata](https://github.com/Niko1221/Strata) 推理引擎，保留原有模型布局、推理算法和专家缓存机制，将运行时接口、计算算子及相关优化路径迁移至 PPU 原生 HGGC 技术体系。目前已在 ZW810E 上完成独立构建，并在 CUDA 兼容容器外跑通真实文本和视觉推理。

> 已验证范围主要是 Linux 原生推理引擎，不代表原版所有桌面应用、平台、模型及硬件特有功能均已验证。

## 两条适配路线

| 路线 | 实现方式 | 工作定位 |
|---|---|---|
| 容器内适配 | 利用平头哥提供的 CUDA 兼容工具链，保留 Strata 原本的 CUDA 编程接口，进行少量兼容性修改。 | 验证国产 PPU 平台部署的可行性。 |
| **容器外原生适配** | **将 Strata 的 CUDA 接口、算子及相关优化机制迁移到 PPU 原生 HGGC 技术体系，完成脱离 CUDA 兼容容器的编译与推理。** | **本项目核心技术贡献。** |

本仓库以容器外原生适配源码为主，容器内结果用于说明前期部署可行性。项目保留 Strata 的模型格式、专家调度和推理逻辑，并逐项验证原版功能。

## 核心技术工作

- **原生构建与运行时接入：** HG 语言编译、CMake 构建适配、HGGC Runtime 和 acBLAS 原生链接。
- **计算算子迁移：** 量化矩阵向量乘法、矩阵乘法、MoE 专家 gate/up/down 投影及融合算子；修复精度和累加顺序差异。
- **优化机制适配：** 基于 hggcMemcpyBatchAsync 的批量 DMA、基于设备信号和依赖调度的 PDL 功能实现、HGGC WMMA 与 MMQ 路径，以及 CUDA cluster 相关选择操作的功能替代方案。
- **推理引擎功能：** 专家缓存、计算图、KV 缓存调整、多卡切分、批处理、MTP 和原生视觉后端。
- **可复现性验证：** 固定依赖版本，验证模型权重，提供设备选择保护、独立文本和视觉构建，以及正确性检测记录。

迁移过程中利用 Sailify 和 cmake-hgcc 辅助转换源码与构建配置，对不能直接转换的部分进行人工实现和数值验证。

详见[原生适配技术说明及具体源码位置](PPU_PORTING.md)。

## PPU 实验结果

测试模型为 Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S。以下分别展示两条 PPU 适配路线的实验结果，不作跨硬件性能排名。各设置预热一次、正式测量三次，生成 64 个 token，报告中位数。

### 容器内适配

| 专家缓存 | 输入 token 数 | 预填充（token/s） | 解码（token/s） |
|---|---:|---:|---:|
| 固定 37.19 GiB | 97 | 104.63 | 34.93 |
| 固定 37.19 GiB | 539 | 180.52 | 34.17 |
| 固定 37.19 GiB | 2089 | 199.75 | 34.12 |
| 自动 46.84 GiB | 97 | 102.48 | 44.31 |
| 自动 46.84 GiB | 539 | 174.36 | 43.07 |
| 自动 46.84 GiB | 2089 | 191.90 | 42.06 |

### 容器外原生适配

固定专家缓存为 19,523 个槽位（37.19 GiB）。

| 输入 token 数 | 预填充（token/s） | 解码（token/s） | 计算耗时（s） |
|---:|---:|---:|---:|
| 97 | 54.69 | 25.40 | 4.262 |
| 539 | 142.97 | 25.48 | 6.275 |
| 2089 | 172.74 | 25.57 | 14.591 |

以表中输入 2089 个 token 的原生配置为基准，对比预填充分块大小为 64 和 2048 个 token 时的推理表现。分块设为 2048 后，预填充吞吐量由 172.74 提高至 450.73 token/s，提升约 160.93%；解码吞吐量由 25.57 降至 25.02 token/s；预填充与解码的合计计算耗时由 14.591 秒缩短至 7.185 秒，降低约 50.76%。两组实验均生成了 64 个 token，输出的 token ID 序列逐位一致。

[详细实验方法、完整统计数据及图表](benchmarks/README.md)。

[Strata-PPU 技术报告](TECHNICAL_REPORT.zh-CN.md)

## 编译与运行

已验证环境：Linux x86-64、PPU ZW810E、HGGC SDK 2.2.1-184ee6、GCC 10.2.1、CMake 3.26.5；建议 Python 3.10+。样例模型权重约 83.62 GB，另需预留 pack 和构建存储空间。SDK、驱动及模型需依据各自授权独立获取。

安装 SDK 后，从仓库根目录执行：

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

构建脚本使用新的构建目录，并在编译阶段屏蔽加速设备。模型获取、SHA-256 校验、CPU pack、分词、设备选择、首次推理及输出解码的完整流程见[编译与部署指南](BUILD_PPU.md)。仅使用明确分配且空闲的设备，运行前确认宿主与运行时编号映射。该指南也包含可选的原生视觉构建流程。原生版不采用上游 CUDA 自动安装流程。

## 功能验收与当前边界

- 独立构建的文本和视觉程序已成功链接 HGGC/acBLAS，并在兼容容器外完成真实模型推理。
- 已对照原版源码并验证 130 项可用测试路径。
- 详见[独立构建与推理验收](VALIDATION.md)。

当前已验证的是 Strata 的核心原生推理路径及明确范围内的功能。后续重点为原生性能调优和扩大真实模型覆盖。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [src/](src/)、[include/](include/) | 原生推理引擎和计算算子 |
| [cmake/](cmake/)、[third_party/](third_party/) | 原生构建配置与已准备的第三方依赖 |
| [tests/](tests/) | 正确性检测 |
| [tools/](tools/) | 构建、模型校验与首次推理工具 |
| [benchmarks/](benchmarks/) | 实验数据与功能验收矩阵 |
| [BUILD_PPU.md](BUILD_PPU.md) | 编译与部署指南 |
| [PPU_PORTING.md](PPU_PORTING.md) | 原生适配技术说明 |
| [RELEASE_SCOPE.md](RELEASE_SCOPE.md) | 源码及发布范围 |

## 致谢与许可

本项目基于原版 Strata 提交 `9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4`。原有推理算法和项目归属于上游作者。具体许可与第三方归属见 [LICENSE](LICENSE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [licenses/](licenses/)。本项目不分发专有 SDK、模型权重或设备驱动。

贡献方式及安全问题报告见 [CONTRIBUTING.md](CONTRIBUTING.md) 和 [SECURITY.md](SECURITY.md)。

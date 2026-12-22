# Strata 从 CUDA 迁移到平头哥 PPU 的源码改动

Strata-PPU 保留了[原版 Strata](https://github.com/Niko1221/Strata/commit/9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4)的模型格式和推理算法，改用 HGGC 接口管理设备资源并执行计算。本文所列源码位置对应使用 HGGC SDK 2.2.1-184ee6 测试的版本。

## 自动转换与手工适配

Sailify 负责替换有对应关系的 CUDA 函数、类型、头文件和宏，cmake-hgcc 为 CMake 提供 HG 语言支持。依赖 CUDA 硬件特性的算子还需手工修改。例如，原版通过程序化依赖启动（PDL）允许后续内核提前加载权重。PPU 版用两个设备信号分别控制权重加载和结果读取，并通过测试核对任务顺序与计算结果。

## 关键改动

| 模块 | 原 CUDA 实现 | PPU 适配方法及具体位置 |
|---|---|---|
| 原生构建 | CUDA 语言、CUDA Runtime、cuBLAS | [CMakeLists.txt](CMakeLists.txt#L171)：保留 `.cu` 扩展名，使用 HG 编译器编译内核，通过 `HGGCToolkit` 查找并链接 `HGGC::hggcrt` 和 `HGGC::acblas`。[MMQ 构建脚本](cmake/strata_hggc_mmq.cmake) 将两套 GGML 源码和融合内核加入编译目标。 |
| 运行时、BLAS、基本算子 | cudaMalloc/Memcpy/Stream/Event/Graph、cuBLAS、CUDA 半精度 | 将 CUDA 和 cuBLAS 调用替换为对应的 HGGC 和 acBLAS 接口，在 [.ppu_compat](.ppu_compat/) 中生成兼容头文件，并按 SDK 的函数签名调整参数和宏。 |
| PDL | CUDA 的 `griddepcontrol` 指令、内核启动属性和计算图依赖设置 | [pdl.hpp](include/strata/kernels/pdl.hpp#L28)、[verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L1660)、[verify.cpp](src/core/verify.cpp#L2368)：用设备信号控制权重预加载和结果读取，检测等待操作中的错误，并保留关闭 PDL 和暂存计算图的选项。 |
| 批量 DMA | CUDA 批量复制 | [dma_batch.hpp](include/strata/core/dma_batch.hpp#L82)：使用 `hggcMemcpyBatchAsync` 批量复制数据，无法批量复制时改为逐块复制。`verify.cpp` 和 `generate.cpp` 中的数据读写顺序保持不变。 |
| 量化 MMQ / Direct | GGML CUDA 量化矩阵乘法及直接指针表 | [prepare-hggc-mmq.py](prepare-hggc-mmq.py)、[strata_hggc_mmq.cmake](cmake/strata_hggc_mmq.cmake)、[moe_mmq.cu](src/prefill/moe_mmq.cu#L502)、[prefill.cpp](src/prefill/prefill.cpp#L1212)：针对 K-quant、IQ、Trellis 和 NVFP4 等格式，改写 GGML 中的量化计算代码及权重指针表。 |
| 专家融合 | 原版 fused gate/up/down CUDA 内核 | [moe_fused.cu](src/prefill/moe_fused.cu)、[moe_fused_iq.cu](src/prefill/moe_fused_iq.cu)、[CMake 开关](cmake/strata_hggc_mmq.cmake#L131)：检查设备属性和共享内存容量，满足条件时调用融合内核。 |
| WMMA | NVIDIA wmma 及矩阵指令 | [iq_kernels.cu](src/kernels/cuda/iq_kernels.cu#L4995)：通过 `hggc_mma.h` 中的 `awmma` 接口执行矩阵运算。[内核选择逻辑](src/kernels/cuda/iq_kernels.cu#L5387) 按原版条件选择 wide、WMMA2 或 narrow 内核，并设置共享内存。 |
| 采样 Argmax 与 QSA Top-K | CUDA cluster 与原版普通归约、选择 | [sampler.cu](src/kernels/cuda/sampler.cu#L1272)、[qsa_select.cu](src/kernels/cuda/qsa_select.cu#L2087)：不支持线程块簇的设备通过合并多个线程块的结果，或分阶段统计分数分布、筛选并写回索引来完成选择。计算图所需的临时空间由 [verify.cpp](src/core/verify.cpp) 管理，选出的索引与参考结果逐项比对。 |
| MMVQ 数值一致性 | CUDA 点积、warp 归约及多列布局 | [native_mmvq.cu](src/kernels/cuda/native_mmvq.cu#L395) 中针对 Q3_K、Q6_K、IQ4_XS 和 Q8_0 等量化格式调整了乘加运算、舍入方式和累加顺序。单列、多列及交错排列三种情况下的计算结果均通过原版算子的对照测试。 |
| 激活量化融合（QFUSE） | 在生成激活值的内核中直接完成量化 | [verify.cpp](src/core/verify.cpp#L162) 和 [verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L273) 让后续算子直接读取前一步生成的 Q8_1 数据，并核对量化结果。 |
| 量化与交错排列（QIL） | 在同一次内核调用中生成量化数据及其交错排列的副本 | [verify.cpp](src/core/verify.cpp#L1329) 根据输入行数和内核支持条件选择融合实现，测试时核对数据排列顺序。 |
| 门控 Delta 网络（GDN） | 按 token 递推更新网络状态，并对输出做归一化 | [verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L1120) 处理递推与归一化计算，测试时核对中间状态和输出。 |
| 超连接（HC） | 读取并混合多个残差分支的输出 | [fused_gr.cu](src/kernels/cuda/fused_gr.cu) 将上一步的写入与当前读取合并，测试时核对混合结果。 |
| 模型加载、KV 缓存、多卡推理与多 token 预测（MTP） | 模型权重的存储方式、键值缓存管理、模型层在多张卡上的分配及候选 token 的生成与验证 | [src/core](src/core/)、[src/program](src/program/)、[src/qwen35](src/qwen35/) 及相关测试改用 HGGC 接口，保留原版模型协议、权重格式和推理算法。 |
| 视觉 | llama.cpp GGML CUDA backend / MTMD | [视觉后端](third_party/vision-hggc-overlay/llama.cpp/)使用 HGGC 执行计算图。当 HGGC 报告图更新失败、操作不受支持或参数无效时，[更新函数](third_party/vision-hggc-overlay/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu#L2641)会重新创建计算图实例并检查返回状态。[clip.cpp](third_party/vision-hggc-overlay/llama.cpp/tools/mtmd/clip.cpp#L5754) 记录各计算节点实际运行的设备。 |
| 测试 | 原版 CUDA/CPU 正确性测试 | 保留可复用的测试，为 PDL、DMA、融合 IQ、MMQ（K-quant、Trellis、W4A4）和 WMMA 增补 HGGC 测试，并将 GNU `--wrap` 的目标改为相应的 HGGC 函数名。 |

## 功能测试范围

文本引擎和视觉编码器均在独立目录中完成编译。[验收清单](benchmarks/validation_inventory.csv)共 146 项，其中 130 项验证了可用的实现路径，涵盖 IQ3_S 文本生成、单卡和双卡推理、多 token 预测（MTP）及红蓝图像识别等。

NVFP4 和 Trellis/Gyro 等格式仅用小规模样例核对了计算结果，尚未测试完整模型。

容器版和宿主机原生版的配置及计时结果分别列于[实验记录](benchmarks/README.md)，编译和推理结果见[测试说明](VALIDATION.md)。

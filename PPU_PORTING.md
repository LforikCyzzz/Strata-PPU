# Strata 从 CUDA 迁移到平头哥 PPU 的源码改动

原生版保留 [Strata 原版](https://github.com/Niko1221/Strata/commit/9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4) 的模型格式和推理算法，改用 HGGC 接口管理设备资源并执行计算。下表按模块列出改动，点击文件名可查看实现。行号对应本次测试所用的源码，开发环境为 HGGC SDK 2.2.1-184ee6。

## 自动转换与手工适配

Sailify 负责替换有对应关系的 CUDA 函数、类型、头文件和宏，cmake-hgcc 为 CMake 提供 HG 语言支持。依赖 CUDA 硬件特性的算子还需手工修改。例如，原版通过程序化依赖启动（PDL）允许后续内核提前加载权重。PPU 版用两个设备信号分别控制权重加载和结果读取，并通过测试核对任务顺序与计算结果。

由于最早保存的转换结果已包含部分手工改动，下表按模块列出最终实现，无法逐行区分工具转换和手工修改。

## 关键改动

| 模块 | 原 CUDA 实现 | PPU 适配方法及具体位置 |
|---|---|---|
| 原生构建 | CUDA 语言、CUDA Runtime、cuBLAS | [CMakeLists.txt](CMakeLists.txt#L171)：HG 语言、保留 .cu 扩展、HGGCToolkit、HGGC::hggcrt、HGGC::acblas；[MMQ CMake](cmake/strata_hggc_mmq.cmake) 将两套 GGML 源码和融合内核加入编译目标。 |
| 运行时、BLAS、基本算子 | cudaMalloc/Memcpy/Stream/Event/Graph、cuBLAS、CUDA 半精度 | 批量转换到 hggc/acblas 对应接口，生成 [.ppu_compat](.ppu_compat/) 兼容头；按 SDK 的函数签名调整参数和宏，逐项检查调用结果。 |
| PDL | CUDA 的 `griddepcontrol` 指令、内核启动属性和计算图依赖设置 | [pdl.hpp](include/strata/kernels/pdl.hpp#L28)、[verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L1660)、[verify.cpp](src/core/verify.cpp#L2368)：用设备信号控制权重预加载和结果读取，检测等待操作中的错误，并保留关闭 PDL 和暂存计算图的选项。 |
| 批量 DMA | CUDA 批量复制 | [dma_batch.hpp](include/strata/core/dma_batch.hpp#L82)：调用 hggcMemcpyBatchAsync，按 SDK 要求传参。无法批量复制时仍可逐块复制，verify.cpp 和 generate.cpp 沿用原来的读写顺序。 |
| 量化 MMQ / Direct | GGML CUDA 量化矩阵乘法及直接指针表 | [prepare-hggc-mmq.py](prepare-hggc-mmq.py)、[strata_hggc_mmq.cmake](cmake/strata_hggc_mmq.cmake)、[moe_mmq.cu](src/prefill/moe_mmq.cu#L502)、[prefill.cpp](src/prefill/prefill.cpp#L1212)：针对 K-quant、IQ、Trellis 和 NVFP4 等格式，改写 GGML 中的量化计算代码及权重指针表。 |
| 专家融合 | 原版 fused gate/up/down CUDA 内核 | [moe_fused.cu](src/prefill/moe_fused.cu)、[moe_fused_iq.cu](src/prefill/moe_fused_iq.cu)、[CMake 开关](cmake/strata_hggc_mmq.cmake#L131)：检查设备属性和共享内存容量，满足条件时调用融合内核。 |
| WMMA | NVIDIA wmma 及矩阵指令 | [iq_kernels.cu](src/kernels/cuda/iq_kernels.cu#L4995)：采用 hggc_mma.h / awmma；[分组发射](src/kernels/cuda/iq_kernels.cu#L5387) 按原版条件选择 wide、WMMA2 或 narrow 内核，并设置共享内存。 |
| 采样 Argmax 与 QSA Top-K | CUDA cluster 与原版普通归约、选择 | [sampler.cu](src/kernels/cuda/sampler.cu#L1272)、[qsa_select.cu](src/kernels/cuda/qsa_select.cu#L2087)：不支持线程块簇的设备通过合并多个线程块的结果，或分阶段统计分数分布、筛选并写回索引来完成选择。计算图所需的临时空间由 [verify.cpp](src/core/verify.cpp) 管理，选出的索引与参考结果逐项比对。 |
| MMVQ 数值一致性 | CUDA 点积、warp 归约及多列布局 | [native_mmvq.cu](src/kernels/cuda/native_mmvq.cu#L395)  中针对 Q3_K、Q6_K、IQ4_XS 和 Q8_0 等量化格式调整了乘加运算、舍入方式和累加顺序。单列、多列及交错排列三种情况下的计算结果均通过原版算子的对照测试。 |
| QFUSE / QIL / GDN / HC | 在生成中间结果的内核中完成量化，以及数据布局合并、递推和混合运算 | [verify.cpp](src/core/verify.cpp#L204)、[verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L273)、[fused_gr.cu](src/kernels/cuda/fused_gr.cu)：调整内核选择条件并核对中间值和模型输出，其他优化选项组合仍需单独测试。 |
| 模型、KV、层切分、MTP | 原版模型布局、缓存/跨卡/草稿逻辑 | src/core、src/program、src/qwen35 及对应测试改用 HGGC 接口，保留原版模型协议、权重格式和算法。 |
| 视觉 | llama.cpp GGML CUDA backend / MTMD | [vision overlay](third_party/vision-hggc-overlay/llama.cpp/) 独立转换后的 GPU 后端；[graph update](third_party/vision-hggc-overlay/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu#L2641) 处理无法原地更新的 SDK 状态，重新实例化且检查错误；[clip.cpp](third_party/vision-hggc-overlay/llama.cpp/tools/mtmd/clip.cpp#L5754) 记录各计算节点实际运行的设备。 |
| 测试 | 原版 CUDA/CPU 正确性测试 | 保留可复用的测试，为 PDL、DMA、融合 IQ、MMQ（K-quant、Trellis、W4A4）和 WMMA 增补 HGGC 测试，并将 GNU `--wrap` 的目标改为相应的 HGGC 函数名。 |

## 功能测试范围

文本引擎和视觉编码器均已在独立目录编译，原版测试中适用的 130 项已在 PPU 上完成验证。完整模型实验包括 IQ3_S 文本生成、单卡和双卡运行、多 token 预测（MTP）以及红蓝图像识别。部分量化格式只做了小样例数值对照，尚未逐个测试完整模型和所有服务组合。

同卡测试中，原生版解码速度仍低于容器版。各组配置和计时结果见[实验记录](benchmarks/README.md)，编译和推理结果见[测试说明](VALIDATION.md)。

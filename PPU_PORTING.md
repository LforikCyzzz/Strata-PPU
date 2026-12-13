# Strata 从 CUDA 迁移到平头哥 PPU 的源码改动

原生版保留 [Strata 原版](https://github.com/Niko1221/Strata/commit/9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4) 的模型格式和推理算法，改用 HGGC 接口管理设备资源并执行计算。下表按模块列出改动，点击文件名可查看实现。行号对应本次测试所用的源码，开发环境为 HGGC SDK 2.2.1-184ee6。

## 自动转换与手工适配

Sailify 可以替换有对应关系的函数、类型、头文件和宏，cmake-hgcc 为 CMake 提供 HG 语言支持。对于依赖 CUDA 硬件特性的算子，仍需逐项检查。例如，后一个内核能否提前读取权重、何时能读取前一步的输出，取决于两个任务之间的同步方式。原生版使用设备信号控制 PDL 的等待时机，测试分别核对执行顺序和计算结果。

最早保存的转换目录已包含部分手工改动，所以下表按最终代码说明各模块的变化，无法逐行区分自动转换和手工修改。

## 关键改动

| 模块 | 原 CUDA 实现 | PPU 适配方法及具体位置 |
|---|---|---|
| 原生构建 | CUDA 语言、CUDA Runtime、cuBLAS | [CMakeLists.txt](CMakeLists.txt#L171)：HG 语言、保留 .cu 扩展、HGGCToolkit、HGGC::hggcrt、HGGC::acblas；[MMQ CMake](cmake/strata_hggc_mmq.cmake) 将两套 GGML 源码和融合内核加入编译目标。 |
| 运行时、BLAS、基本算子 | cudaMalloc/Memcpy/Stream/Event/Graph、cuBLAS、CUDA 半精度 | 批量转换到 hggc/acblas 对应接口，生成 [.ppu_compat](.ppu_compat/) 兼容头；按 SDK 的函数签名调整参数和宏，逐项检查调用结果。 |
| PDL | 原 CUDA griddepcontrol、launch attributes 和程序化 graph 特性 | [pdl.hpp](include/strata/kernels/pdl.hpp#L28)、[verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L1660)、[verify.cpp](src/core/verify.cpp#L2368)：用设备信号控制权重预加载和结果读取，检查等待是否失败。保留关闭 PDL 和暂存计算图的选项。 |
| 批量 DMA | CUDA 批量复制 | [dma_batch.hpp](include/strata/core/dma_batch.hpp#L82)：调用 hggcMemcpyBatchAsync，按 SDK 要求传参。无法批量复制时仍可逐块复制，verify.cpp 和 generate.cpp 沿用原来的读写顺序。 |
| 量化 MMQ / Direct | GGML CUDA 量化矩阵乘法及直接指针表 | [prepare-hggc-mmq.py](prepare-hggc-mmq.py)、[strata_hggc_mmq.cmake](cmake/strata_hggc_mmq.cmake)、[moe_mmq.cu](src/prefill/moe_mmq.cu#L502)、[prefill.cpp](src/prefill/prefill.cpp#L1212)：在指定版本的 GGML 源码中改写 K-quant、IQ、Trellis、NVFP4 软件路径与指针表。 |
| 专家融合 | 原版 fused gate/up/down CUDA 内核 | [moe_fused.cu](src/prefill/moe_fused.cu)、[moe_fused_iq.cu](src/prefill/moe_fused_iq.cu)、[CMake 开关](cmake/strata_hggc_mmq.cmake#L131)：检查设备属性和共享内存容量，满足条件时调用融合内核。 |
| WMMA | NVIDIA wmma 及矩阵指令 | [iq_kernels.cu](src/kernels/cuda/iq_kernels.cu#L4995)：采用 hggc_mma.h / awmma；[分组发射](src/kernels/cuda/iq_kernels.cu#L5387) 按原版条件选择 wide、WMMA2 或 narrow 内核，并设置共享内存。 |
| 采样 Argmax 与 QSA Top-K | CUDA cluster 与原版普通归约、选择 | [sampler.cu](src/kernels/cuda/sampler.cu#L1272)、[qsa_select.cu](src/kernels/cuda/qsa_select.cu#L2087)：非 cluster 设备使用多块归约或分阶段直方图/计数/写回；[verify.cpp](src/core/verify.cpp) 管理图内工作区。用参考结果核对选中的索引。 |
| MMVQ 数值一致性 | CUDA 点积、warp 归约及多列布局 | [native_mmvq.cu](src/kernels/cuda/native_mmvq.cu#L395) 等位置：对 Q3_K、Q6_K、IQ4_XS、Q8_0 等显式处理乘加、舍入和累加顺序，修复 HGGC 单列/多列/交错路径差异；原版算子对照通过。 |
| QFUSE / QIL / GDN / HC | 生产者内量化及合并布局、递推与混合 | [verify.cpp](src/core/verify.cpp#L204)、[verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L273)、[fused_gr.cu](src/kernels/cuda/fused_gr.cu)：调整内核选择条件，核对中间值和模型输出。不同开关组合仍需分别测试。 |
| 模型、KV、层切分、MTP | 原版模型布局、缓存/跨卡/草稿逻辑 | src/core、src/program、src/qwen35 及对应测试改用 HGGC 接口，保留原版模型协议、权重格式和算法。 |
| 视觉 | llama.cpp GGML CUDA backend / MTMD | [vision overlay](third_party/vision-hggc-overlay/llama.cpp/) 独立转换后的 GPU 后端；[graph update](third_party/vision-hggc-overlay/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu#L2641) 处理无法原地更新的 SDK 状态，重新实例化且检查错误；[clip.cpp](third_party/vision-hggc-overlay/llama.cpp/tools/mtmd/clip.cpp#L5754) 记录各计算节点实际运行的设备。 |
| 测试 | 原版 CUDA/CPU 正确性测试 | 保留适用目标，对 HGGC 新增/修补 PDL、DMA、融合 IQ、MMQ K-quant/Trellis/W4A4、WMMA 等测试；将 GNU --wrap 的目标改为对应的 HGGC 函数名。 |

## 功能测试范围

文本引擎和视觉编码器均已在独立目录编译，原版测试中适用的 130 项已在 PPU 上完成验证。完整模型实验包括 IQ3_S 文本生成、单卡和双卡运行、多 token 预测（MTP）以及红蓝图像识别。部分量化格式只做了小样例数值对照，尚未逐个测试完整模型和所有服务组合。

同卡测试中，原生版解码速度仍低于容器版。各组配置和计时结果见[实验记录](benchmarks/README.md)，编译和推理结果见[测试说明](VALIDATION.md)。

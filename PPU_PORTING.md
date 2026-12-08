# CUDA → native PPU porting notes / CUDA 到原生 PPU 适配说明

## 基准与范围

本项目基于原版 Strata 9de04cd44e927a9a3df6bbc0e94fc1be8b844ba4，移植目标为原生 HGGC SDK 2.2.1-184ee6。先使用 Sailify 批量转换 CUDA 源码，再参考 cmake-hgcc 调整构建，随后对无法直接转换或数值不兼容的部分实施手工修复及原生替代。以下行号对应本发布候选的源码快照；后续改动可能改变行号。原有功能本来已存在的实现不作为本项目新算法宣称。

## 关键改动

| 模块 | 原 CUDA 实现 | PPU 适配方法及具体位置 |
|---|---|---|
| 原生构建 | CUDA 语言、CUDA Runtime、cuBLAS | [CMakeLists.txt](CMakeLists.txt#L171)：HG 语言、保留 .cu 扩展、HGGCToolkit、HGGC::hggcrt、HGGC::acblas；[MMQ CMake](cmake/strata_hggc_mmq.cmake) 登记两套准备后的 GGML 及 fused 内核。工具转换后手工完善配置。 |
| 运行时、BLAS、基本算子 | cudaMalloc/Memcpy/Stream/Event/Graph、cuBLAS、CUDA 半精度 | 批量转换到 hggc/acblas 对应接口，生成 [.ppu_compat](.ppu_compat/) 兼容头；按 SDK 支持范围修补签名和宏。不能根据名字替换认定语义等价。 |
| PDL | 原 CUDA griddepcontrol、launch attributes 和程序化 graph 特性 | [pdl.hpp](include/strata/kernels/pdl.hpp#L28)、[verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L1660)、[verify.cpp](src/core/verify.cpp#L2368)：设备信号、预准备、等待、图依赖和失败检测；保留关闭及图暂存路径。分别验证真实提前执行与数值，不宣称 PTX 指令同构。 |
| 批量 DMA | CUDA 批量复制 | [dma_batch.hpp](include/strata/core/dma_batch.hpp#L82)：调用 hggcMemcpyBatchAsync，处理 SDK 参数和普通逐块拷贝备用路径；verify.cpp、generate.cpp 的实际调用保持数据流语义。 |
| 量化 MMQ / Direct | GGML CUDA 量化矩阵乘法及直接指针表 | [prepare-hggc-mmq.py](prepare-hggc-mmq.py)、[strata_hggc_mmq.cmake](cmake/strata_hggc_mmq.cmake)、[moe_mmq.cu](src/prefill/moe_mmq.cu#L502)、[prefill.cpp](src/prefill/prefill.cpp#L1212)：固定 GGML 转换树，工具转换后处理 K-quant、IQ、Trellis、NVFP4 软件路径与指针表。 |
| 专家融合 | 原版 fused gate/up/down CUDA 内核 | [moe_fused.cu](src/prefill/moe_fused.cu)、[moe_fused_iq.cu](src/prefill/moe_fused_iq.cu)、[CMake 开关](cmake/strata_hggc_mmq.cmake#L131)：适配设备属性、共享内存检查与编译目标；恢复实际分派，不只保留 stub。 |
| WMMA | NVIDIA wmma 及矩阵指令 | [iq_kernels.cu](src/kernels/cuda/iq_kernels.cu#L4995)：采用 hggc_mma.h / awmma；[分组发射](src/kernels/cuda/iq_kernels.cu#L5387) 完成 wide/WMMA2/narrow 分派、共享内存属性；原版支持条件仍适用。 |
| 采样 Argmax 与 QSA Top-K | CUDA cluster 与原版普通归约、选择 | [sampler.cu](src/kernels/cuda/sampler.cu#L1272)、[qsa_select.cu](src/kernels/cuda/qsa_select.cu#L2087)：非 cluster 设备使用多块归约或分阶段直方图/计数/写回；[verify.cpp](src/core/verify.cpp) 管理图内工作区。保留相同选择语义，不宣称具备 CUDA cluster 硬件。 |
| MMVQ 数值一致性 | CUDA 点积、warp 归约及多列布局 | [native_mmvq.cu](src/kernels/cuda/native_mmvq.cu#L395) 等位置：对 Q3_K、Q6_K、IQ4_XS、Q8_0 等显式处理乘加、舍入和累加顺序，修复 HGGC 单列/多列/交错路径差异；原版算子对照通过。 |
| QFUSE / QIL / GDN / HC | 生产者内量化及合并布局、递推与混合 | [verify.cpp](src/core/verify.cpp#L204)、[verify_kernels.cu](src/kernels/cuda/verify_kernels.cu#L273)、[fused_gr.cu](src/kernels/cuda/fused_gr.cu)：恢复兼容分派，核对中间值和整模输出；开关组合仍需性能及一致性评估。 |
| 模型、KV、层切分、MTP | 原版模型布局、缓存/跨卡/草稿逻辑 | src/core、src/program、src/qwen35 及对应测试的 HGGC 调用及编译适配；保持原模型协议和权重格式，复用原版算法。 |
| 视觉 | llama.cpp GGML CUDA backend / MTMD | [vision overlay](third_party/vision-hggc-overlay/llama.cpp/) 独立转换后的 GPU 后端；[graph update](third_party/vision-hggc-overlay/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu#L2641) 处理无法原地更新的 SDK 状态，重新实例化且检查错误；[clip.cpp](third_party/vision-hggc-overlay/llama.cpp/tools/mtmd/clip.cpp#L5754) 审计计算节点分派。 |
| 测试 | 原版 CUDA/CPU 正确性测试 | 保留适用目标，对 HGGC 新增/修补 PDL、DMA、融合 IQ、MMQ K-quant/Trellis/W4A4、WMMA 等测试；修复 GNU --wrap 的实际 HGGC 符号。 |

## 自动转换与手工修改的边界

Sailify 的主要贡献是批量替换 API、类型、头文件及兼容宏，cmake-hgcc 提供 HG 语言构建支持。构建补齐、设备能力分支、PDL 替代、批量 DMA 接口差异、WMMA、融合及精确舍入、视觉图更新等有明确的手工补丁或独立试验记录。早期本地 converted 树并非严格纯自动输出，因此不能仅凭文件差异把每行唯一归因于工具或人工；原版与最终源码的完整 diff 是可核实事实，分类说明针对已知改动。

## 验证边界

核心功能验收包含真实 IQ3_S 文本、单/双卡、MTP、视觉与部分量化格式的小型权重对照。已验证原版 130 项可用测试路径。真实 CUDA 指令机制、全部完整量化模型、所有服务组合及性能等效不在已确认范围。原生统一版在同卡对照中的解码仍慢于容器版；后续继续优化。本候选已在独立目录完成文本引擎与视觉编码器构建及真实模型短文本和红蓝图像端到端验证，见 VALIDATION.md。


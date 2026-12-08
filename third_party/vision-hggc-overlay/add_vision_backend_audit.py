#!/usr/bin/env python3
"""Instrument only native candidate mtmd to show which device owns computed graph nodes."""
from pathlib import Path
p=Path(__file__).resolve().parent/'llama.cpp/tools/mtmd/clip.cpp'
s=p.read_text();a='    auto status = ggml_backend_sched_graph_compute(ctx->sched.get(), gf);'
assert s.count(a)==1
b='''    // Audit only: log assignment immediately before execution, without changing placement.
    if (ctx->backend != ctx->backend_cpu) {
        int gpu_nodes = 0, cpu_nodes = 0, meta_nodes = 0, unknown_nodes = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
                ++meta_nodes; continue;
            }
            auto b = ggml_backend_sched_get_tensor_backend(ctx->sched.get(), node);
            if (b == ctx->backend) ++gpu_nodes;
            else if (b == ctx->backend_cpu) {
                ++cpu_nodes;
                std::fprintf(stderr, "STRATA_VISION_AUDIT CPU_OP %s %s\\n", ggml_op_name(node->op), node->name);
            } else ++unknown_nodes;
        }
        std::fprintf(stderr, "STRATA_VISION_AUDIT backend=%s accelerated=%d cpu=%d meta=%d unknown=%d\\n",
                     ggml_backend_name(ctx->backend), gpu_nodes, cpu_nodes, meta_nodes, unknown_nodes);
    } else {
        std::fprintf(stderr, "STRATA_VISION_AUDIT backend=CPU\\n");
    }
'''
p.write_text(s.replace(a,b+a));print('Native mtmd graph placement audit inserted')

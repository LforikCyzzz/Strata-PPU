// Regenerate the PLE block oracle with CPU ggml from the five-step fixture.
#include "ggml.h"
#include "ggml-cpu.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) try {
    if (argc != 3) throw std::runtime_error("usage: ple_reference ple_in.bin new_output.bin");
    std::ifstream in(argv[1], std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    constexpr int n = 2560, groups = 4, width = n * groups, steps = 5, taps = 4, dilation = 3;
    constexpr int history = dilation * (taps - 1);
    std::array<int32_t, 5> shape;
    float eps;
    in.read(reinterpret_cast<char *>(shape.data()), sizeof(shape));
    in.read(reinterpret_cast<char *>(&eps), sizeof(eps));
    if (shape != std::array<int32_t, 5>{n, groups, steps, taps, dilation} || eps != 1e-6f)
        throw std::runtime_error("unexpected fixture geometry");
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({256u << 20, nullptr, false}), ggml_free);
    auto *c = ctx.get();
    if (!c) throw std::runtime_error("ggml initialization failed");
    auto load = [&](int rows, int cols) {
        auto *x = ggml_new_tensor_2d(c, GGML_TYPE_F32, rows, cols);
        in.read(static_cast<char *>(x->data), ggml_nbytes(x));
        return x;
    };
    auto *emb = load(n, steps);
    auto *hidden = load(n, groups * steps);
    auto *wk = load(n, width);
    auto *wv = load(n, n);
    auto *nk = load(n, groups);
    auto *nq = load(n, groups);
    auto *nc = load(n, groups);
    auto *conv = load(taps, width);
    auto *past = load(history, width);
    if (in.peek() != EOF) throw std::runtime_error("extra fixture bytes");
    auto norm = [&](ggml_tensor *x, ggml_tensor *w) {
        return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
    };
    auto *key = norm(ggml_reshape_2d(c, ggml_mul_mat(c, wk, emb), n, groups * steps), nk);
    auto *value = ggml_mul_mat(c, wv, emb);
    auto *score = ggml_scale(c, ggml_sum_rows(c, ggml_mul(c, key, norm(hidden, nq))), 1.f / std::sqrt(float(n)));
    auto *mag = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, score), eps, INFINITY));
    auto *gate = ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, score), mag));
    auto *broadcast = ggml_repeat(c, ggml_reshape_3d(c, value, n, 1, steps),
                                  ggml_reshape_3d(c, hidden, n, groups, steps));
    auto *gated = ggml_mul(c, ggml_reshape_2d(c, broadcast, n, groups * steps), gate);
    auto *normalized = norm(gated, nc);
    auto *seq = ggml_concat(c, past, ggml_cont(c, ggml_transpose(c,
        ggml_reshape_2d(c, normalized, width, steps))), 0);
    // Materialize dilated windows explicitly. ggml views require contiguous axis zero.
    std::vector<ggml_tensor *> slices;
    for (int k = 0; k < taps; ++k)
        slices.push_back(ggml_view_3d(c, seq, 1, width, steps, seq->nb[1], sizeof(float), k * dilation * sizeof(float)));
    auto *windows = ggml_cont(c, slices[0]);
    for (int k = 1; k < taps; ++k)
        windows = ggml_concat(c, windows, ggml_cont(c, slices[k]), 0);
    auto *y = ggml_silu(c, ggml_reshape_2d(c, ggml_sum_rows(c, ggml_mul(c, windows, conv)), n, groups * steps));
    auto *result = ggml_add(c, ggml_add(c, hidden, gated), y);
    auto *graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, result);
    if (ggml_graph_compute_with_ctx(c, graph, 2) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("ggml graph failed");
    if (std::ifstream(argv[2]).good()) throw std::runtime_error("output already exists");
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    const int32_t header[] = {n, width, steps};
    out.write(reinterpret_cast<const char *>(header), sizeof(header));
    for (auto *x : {key, value, gate, gated, normalized, y, result}) {
        if (!ggml_is_contiguous(x)) throw std::runtime_error("non-contiguous result");
        for (int64_t j = 0; j < ggml_nelements(x); ++j)
            if (!std::isfinite(ggml_get_data_f32(x)[j])) throw std::runtime_error("non-finite result");
        out.write(static_cast<const char *>(x->data), ggml_nbytes(x));
    }
    out.close();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

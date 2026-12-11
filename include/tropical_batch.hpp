#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tropical {

struct BatchConfig {
    int M = 0;
    int K = 0;
    int N = 0;
    int batch_size = 1;
    bool gpu_resident = false;
    bool reuse_buffers = true;
};

struct BatchResult {
    int batch_size;
    int M, K, N;
    double h2d_ms = 0.0;
    double kernel_ms_total = 0.0;
    double kernel_ms_per_op = 0.0;
    double d2h_ms = 0.0;
    double end_to_end_ms = 0.0;
    double ms_per_operation = 0.0;
    double geval_per_sec = 0.0;
    bool validation = false;
    int temp_c = 0;
};

BatchResult tropical_batch(const BatchConfig& config,
                           const int8_t* host_a,
                           const int8_t* host_b,
                           int16_t* host_c);

} // namespace tropical
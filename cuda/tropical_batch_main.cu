#include "tropical_batch.hpp"
#include "benchmark.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int arg_or(char** argv, int argc, int pos, int fallback) {
    return argc > pos ? std::max(1, std::atoi(argv[pos])) : fallback;
}

int main(int argc, char** argv) {
    const int M = arg_or(argv, argc, 1, 128);
    const int K = arg_or(argv, argc, 2, 128);
    const int N = arg_or(argv, argc, 3, 128);
    const int batch_size = arg_or(argv, argc, 4, 1);
    const bool gpu_resident = argc > 5 && std::string(argv[5]) == "--resident";
    const bool json = argc > 6 && std::string(argv[6]) == "--json";

    std::mt19937 rng(0x5eed1234);
    std::uniform_int_distribution<int> dist(-128, 127);

    const size_t size_A = static_cast<size_t>(M) * K;
    const size_t size_B = static_cast<size_t>(K) * N;
    const size_t size_C = static_cast<size_t>(M) * N;

    // Generate all batch data
    std::vector<int8_t> host_a(size_A * batch_size);
    std::vector<int8_t> host_b(size_B * batch_size);
    std::vector<int16_t> host_c(size_C * batch_size);

    for (auto& x : host_a) x = static_cast<int8_t>(dist(rng));
    for (auto& x : host_b) x = static_cast<int8_t>(dist(rng));

    tropical::BatchConfig config;
    config.M = M;
    config.K = K;
    config.N = N;
    config.batch_size = batch_size;
    config.gpu_resident = gpu_resident;
    config.reuse_buffers = true;

    tropical::BatchResult result = tropical_batch(config,
                                                  host_a.data(),
                                                  host_b.data(),
                                                  host_c.data());

    if (json) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(6);
        ss << "{\n"
           << "  \"shape_mkn\": [" << M << ", " << K << ", " << N << "],\n"
           << "  \"batch_size\": " << batch_size << ",\n"
           << "  \"backend\": \"" << (gpu_resident ? "cuda_resident" : "cuda_host") << "\",\n"
           << "  \"h2d_ms\": " << result.h2d_ms << ",\n"
           << "  \"kernel_ms_total\": " << result.kernel_ms_total << ",\n"
           << "  \"kernel_ms_per_op\": " << result.kernel_ms_per_op << ",\n"
           << "  \"d2h_ms\": " << result.d2h_ms << ",\n"
           << "  \"end_to_end_ms\": " << result.end_to_end_ms << ",\n"
           << "  \"ms_per_operation\": " << result.ms_per_operation << ",\n"
           << "  \"gevall_per_sec\": " << std::scientific << result.geval_per_sec << ",\n"
           << "  \"validation\": " << (result.validation ? "true" : "false") << ",\n"
           << "  \"temperature_c\": " << result.temp_c << ",\n"
           << "  \"data_residency\": \"" << (gpu_resident ? "gpu_resident" : "host") << "\"\n"
           << "}";
        std::cout << ss.str() << "\n";
    } else {
        std::cout << "=== α.7 Batch Benchmark ===\n";
        std::cout << "Shape: " << M << "³, Batch: " << batch_size << "\n";
        std::cout << "Residency: " << (gpu_resident ? "GPU-resident" : "Host") << "\n";
        std::cout << "H2D: " << result.h2d_ms << " ms\n";
        std::cout << "Kernel total: " << result.kernel_ms_total << " ms\n";
        std::cout << "Kernel per op: " << result.kernel_ms_per_op << " ms\n";
        std::cout << "D2H: " << result.d2h_ms << " ms\n";
        std::cout << "End-to-end: " << result.end_to_end_ms << " ms\n";
        std::cout << "Per operation: " << result.ms_per_operation << " ms\n";
        std::cout << std::scientific << "GigaEval/s: " << result.geval_per_sec << "\n";
        std::cout << std::fixed << "Validation: " << (result.validation ? "PASS" : "FAIL") << "\n";
    }

    return result.validation ? 0 : 2;
}
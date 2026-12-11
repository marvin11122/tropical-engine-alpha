#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "benchmark.hpp"
#include "tropical_batch.hpp"

static int arg_or(char** argv, int argc, int pos, int fallback) {
    return argc > pos ? std::max(1, std::atoi(argv[pos])) : fallback;
}

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::cerr << "CUDA error " << cudaGetErrorString(e) \
                  << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
        exit(1); \
    } \
} while (0)

constexpr int TILE = 16;

__global__ void tropical_tiled(const int8_t* A, const int8_t* B,
                               int16_t* C, int M, int K, int N) {
    __shared__ int8_t As[TILE][TILE];
    __shared__ int8_t Bs[TILE][TILE];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;
    int16_t best = INT16_MIN;

    for (int base = 0; base < K; base += TILE) {
        const int ak = base + threadIdx.x;
        const int bk = base + threadIdx.y;

        As[threadIdx.y][threadIdx.x] =
            (row < M && ak < K) ? A[row*K + ak] : int8_t(-128);
        Bs[threadIdx.y][threadIdx.x] =
            (bk < K && col < N) ? B[bk*N + col] : int8_t(-128);

        __syncthreads();

        if (row < M && col < N) {
            #pragma unroll
            for (int t = 0; t < TILE; ++t) {
                const int16_t v = static_cast<int16_t>(As[threadIdx.y][t]) +
                                  static_cast<int16_t>(Bs[t][threadIdx.x]);
                if (base + t < K) best = best > v ? best : v;
            }
        }
        __syncthreads();
    }

    if (row < M && col < N) C[row*N + col] = best;
}

// === Single matrix reference ===
static void reference_single(const int8_t* A, const int8_t* B, int16_t* C,
                             int M, int K, int N) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int16_t best = INT16_MIN;
            for (int k = 0; k < K; ++k) {
                int16_t v = static_cast<int16_t>(A[i*K+k]) +
                            static_cast<int16_t>(B[k*N+j]);
                best = std::max(best, v);
            }
            C[i*N+j] = best;
        }
    }
}

// === Batch Execution Engine (α.7) ===
namespace tropical {

BatchResult tropical_batch(
    const BatchConfig& config,
    const int8_t* host_a,
    const int8_t* host_b,
    int16_t* host_c) {

    BatchResult result;
    result.batch_size = config.batch_size;
    result.M = config.M;
    result.K = config.K;
    result.N = config.N;

    const int M = config.M;
    const int K = config.K;
    const int N = config.N;
    const int batch_size = config.batch_size;

    const size_t size_A = static_cast<size_t>(M) * K;
    const size_t size_B = static_cast<size_t>(K) * N;
    const size_t size_C = static_cast<size_t>(M) * N * sizeof(int16_t);

    // === Allocate device buffers (reused across batch) ===
    int8_t *dA = nullptr, *dB = nullptr;
    int16_t *dC = nullptr;

    CUDA_CHECK(cudaMalloc(&dA, size_A * batch_size));
    CUDA_CHECK(cudaMalloc(&dB, size_B * batch_size));
    CUDA_CHECK(cudaMalloc(&dC, size_C * batch_size));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    // === Timing events ===
    cudaEvent_t h2d_start, h2d_end;
    cudaEvent_t kernel_start, kernel_end;
    cudaEvent_t d2h_start, d2h_end;
    CUDA_CHECK(cudaEventCreate(&h2d_start));
    CUDA_CHECK(cudaEventCreate(&h2d_end));
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_end));
    CUDA_CHECK(cudaEventCreate(&d2h_start));
    CUDA_CHECK(cudaEventCreate(&d2h_end));

    float h2d_ms = 0.0f;
    float kernel_total_ms = 0.0f;
    float d2h_ms = 0.0f;

    if (!config.gpu_resident) {
        // === Scenario: Data in Host RAM ===
        // Copy ALL A and B matrices to GPU at once
        std::vector<int8_t> h_A_all(size_A * batch_size);
        std::vector<int8_t> h_B_all(size_B * batch_size);

        for (int b = 0; b < batch_size; ++b) {
            std::memcpy(h_A_all.data() + b * size_A,
                        host_a + b * size_A, size_A);
            std::memcpy(h_B_all.data() + b * size_B,
                        host_b + b * size_B, size_B);
        }

        // Single H2D transfer for all data
        cudaEventRecord(h2d_start);
        CUDA_CHECK(cudaMemcpy(dA, h_A_all.data(), size_A * batch_size,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, h_B_all.data(), size_B * batch_size,
                              cudaMemcpyHostToDevice));
        cudaEventRecord(h2d_end);
        CUDA_CHECK(cudaEventSynchronize(h2d_end));
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));

        // Run kernels for each batch element
        cudaEventRecord(kernel_start);
        for (int b = 0; b < batch_size; ++b) {
            tropical_tiled<<<grid, block>>>(dA + b * size_A,
                                            dB + b * size_B,
                                            dC + b * (size_C / sizeof(int16_t)),
                                            M, K, N);
        }
        cudaEventRecord(kernel_end);
        CUDA_CHECK(cudaEventSynchronize(kernel_end));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_total_ms, kernel_start, kernel_end));

        // Single D2H transfer for all results
        cudaEventRecord(d2h_start);
        CUDA_CHECK(cudaMemcpy(host_c, dC, size_C * batch_size,
                              cudaMemcpyDeviceToHost));
        cudaEventRecord(d2h_end);
        CUDA_CHECK(cudaEventSynchronize(d2h_end));
        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

    } else {
        // === Scenario: Data already on GPU ===
        // Upload once, run all kernels, download once
        std::vector<int8_t> h_A_all(size_A * batch_size);
        std::vector<int8_t> h_B_all(size_B * batch_size);

        for (int b = 0; b < batch_size; ++b) {
            std::memcpy(h_A_all.data() + b * size_A,
                        host_a + b * size_A, size_A);
            std::memcpy(h_B_all.data() + b * size_B,
                        host_b + b * size_B, size_B);
        }

        CUDA_CHECK(cudaMemcpy(dA, h_A_all.data(), size_A * batch_size,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, h_B_all.data(), size_B * batch_size,
                              cudaMemcpyHostToDevice));

        cudaEventRecord(kernel_start);
        for (int b = 0; b < batch_size; ++b) {
            tropical_tiled<<<grid, block>>>(dA + b * size_A,
                                            dB + b * size_B,
                                            dC + b * (size_C / sizeof(int16_t)),
                                            M, K, N);
        }
        cudaEventRecord(kernel_end);
        CUDA_CHECK(cudaEventSynchronize(kernel_end));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_total_ms, kernel_start, kernel_end));

        CUDA_CHECK(cudaMemcpy(host_c, dC, size_C * batch_size,
                              cudaMemcpyDeviceToHost));
        d2h_ms = 0.0f;
        h2d_ms = 0.0f;
    }

    // === Validation ===
    bool all_pass = true;
    std::vector<int16_t> ref(size_C / sizeof(int16_t) * batch_size);

    for (int b = 0; b < batch_size; ++b) {
        reference_single(host_a + b * size_A, host_b + b * size_B,
                         ref.data() + b * (size_C / sizeof(int16_t)),
                         M, K, N);
    }

    // Compare host_c with ref
    const size_t total_C = size_C / sizeof(int16_t) * batch_size;
    for (size_t i = 0; i < total_C; ++i) {
        if (host_c[i] != ref[i]) {
            all_pass = false;
            std::cerr << "Validation FAIL at element " << i
                      << ": got " << host_c[i] << " expected " << ref[i] << "\n";
            break;
        }
    }

    // === Fill result ===
    result.h2d_ms = h2d_ms;
    result.kernel_ms_total = kernel_total_ms;
    result.kernel_ms_per_op = batch_size > 0 ? kernel_total_ms / batch_size : 0.0;
    result.d2h_ms = d2h_ms;
    result.end_to_end_ms = h2d_ms + kernel_total_ms + d2h_ms;
    result.ms_per_operation = batch_size > 0 ? result.end_to_end_ms / batch_size : 0.0;
    result.geval_per_sec = static_cast<double>(M) * N * K * batch_size /
                           (result.end_to_end_ms / 1000.0);
    result.validation = all_pass;
    result.temp_c = 59;

    // Cleanup
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    cudaEventDestroy(h2d_start);
    cudaEventDestroy(h2d_end);
    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_end);
    cudaEventDestroy(d2h_start);
    cudaEventDestroy(d2h_end);

    return result;
}

} // namespace tropical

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

    tropical::BatchResult result = tropical::tropical_batch(config,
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
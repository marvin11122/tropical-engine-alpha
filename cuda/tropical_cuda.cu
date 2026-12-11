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

struct GpuDevice {
    int8_t *dA = nullptr, *dB = nullptr;
    int16_t *dC = nullptr;
    size_t size_A, size_B, size_C;
    dim3 grid, block;
    int M, K, N;

    GpuDevice(int mm, int kk, int nn) : M(mm), K(kk), N(nn) {
        size_A = static_cast<size_t>(M) * K;
        size_B = static_cast<size_t>(K) * N;
        size_C = static_cast<size_t>(M) * N * sizeof(int16_t);

        CUDA_CHECK(cudaMalloc(&dA, size_A));
        CUDA_CHECK(cudaMalloc(&dB, size_B));
        CUDA_CHECK(cudaMalloc(&dC, size_C));

        block = dim3(TILE, TILE);
        grid = dim3((N+TILE-1)/TILE, (M+TILE-1)/TILE);
    }

    ~GpuDevice() {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
    }

    void upload(const int8_t* A, const int8_t* B) {
        CUDA_CHECK(cudaMemcpy(dA, A, size_A, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B, size_B, cudaMemcpyHostToDevice));
    }

    void download(int16_t* out) {
        CUDA_CHECK(cudaMemcpy(out, dC, size_C, cudaMemcpyDeviceToHost));
    }
};

static void reference(const int8_t* A, const int8_t* B, int16_t* C,
                      int M, int K, int N) {
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
        int16_t best = INT16_MIN;
        for (int k = 0; k < K; ++k) {
            int16_t v = static_cast<int16_t>(A[i*K+k]) +
                        static_cast<int16_t>(B[k*N+j]);
            best = std::max(best, v);
        }
        C[i*N+j] = best;
    }
}

int main(int argc, char** argv) {
    const int M = argc > 1 ? std::max(1, std::atoi(argv[1])) : 128;
    const int K = argc > 2 ? std::max(1, std::atoi(argv[2])) : 128;
    const int N = argc > 3 ? std::max(1, std::atoi(argv[3])) : 128;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 100;
    const bool json = argc > 5 && std::string(argv[5]) == "--json";
    const bool gpu_resident = argc > 6 && std::string(argv[6]) == "--gpu-resident";

    // Generate data
    std::mt19937 rng(0x5eed1234);
    std::uniform_int_distribution<int> d(-128, 127);

    std::vector<int8_t> A(static_cast<size_t>(M) * K);
    std::vector<int8_t> B(static_cast<size_t>(K) * N);
    std::vector<int16_t> ref(static_cast<size_t>(M) * N);
    std::vector<int16_t> out(static_cast<size_t>(M) * N);

    for (auto& x : A) x = static_cast<int8_t>(d(rng));
    for (auto& x : B) x = static_cast<int8_t>(d(rng));
    reference(A.data(), B.data(), ref.data(), M, K, N);

    // Timing events
    cudaEvent_t transfer_start, transfer_end, kernel_start, kernel_stop;
    CUDA_CHECK(cudaEventCreate(&transfer_start));
    CUDA_CHECK(cudaEventCreate(&transfer_end));
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_stop));

    float h2d_ms = 0, d2h_ms = 0, kernel_ms = 0, kernel_total_ms = 0;

    if (!gpu_resident) {
        // === Scenario: Data in RAM, need transfers ===
        GpuDevice dev(M, K, N);

        // H2D transfer timing
        cudaEventRecord(transfer_start);
        dev.upload(A.data(), B.data());
        cudaEventRecord(transfer_end);
        CUDA_CHECK(cudaEventSynchronize(transfer_end));

        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, transfer_start, transfer_end));

        // Warmup
        for (int i = 0; i < 5; ++i) {
            tropical_tiled<<<dev.grid, dev.block>>>(dev.dA, dev.dB, dev.dC, M, K, N);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Kernel timing (multiple iterations)
        cudaEventRecord(kernel_start);
        for (int i = 0; i < reps; ++i) {
            tropical_tiled<<<dev.grid, dev.block>>>(dev.dA, dev.dB, dev.dC, M, K, N);
        }
        cudaEventRecord(kernel_stop);
        CUDA_CHECK(cudaEventSynchronize(kernel_stop));

        CUDA_CHECK(cudaEventElapsedTime(&kernel_total_ms, kernel_start, kernel_stop));
        kernel_ms = kernel_total_ms / reps;

        // D2H transfer timing
        cudaEventRecord(transfer_start);
        dev.download(out.data());
        cudaEventRecord(transfer_end);
        CUDA_CHECK(cudaEventSynchronize(transfer_end));

        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, transfer_start, transfer_end));

    } else {
        // === Scenario: Data already on GPU (gpu_resident) ===
        GpuDevice dev(M, K, N);
        dev.upload(A.data(), B.data());

        // Warmup
        for (int i = 0; i < 5; ++i) {
            tropical_tiled<<<dev.grid, dev.block>>>(dev.dA, dev.dB, dev.dC, M, K, N);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // Kernel only timing (no transfers)
        cudaEventRecord(kernel_start);
        for (int i = 0; i < reps; ++i) {
            tropical_tiled<<<dev.grid, dev.block>>>(dev.dA, dev.dB, dev.dC, M, K, N);
        }
        cudaEventRecord(kernel_stop);
        CUDA_CHECK(cudaEventSynchronize(kernel_stop));

        CUDA_CHECK(cudaEventElapsedTime(&kernel_total_ms, kernel_start, kernel_stop));
        kernel_ms = kernel_total_ms / reps;

        dev.download(out.data());
    }

    const bool pass = (out == ref);
    const double elements = static_cast<double>(M) * N * K;
    const double end_to_end_ms = h2d_ms + kernel_total_ms + d2h_ms;

    // JSONL output format for training database
    if (json) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(6);
        ss << "{\n"
           << "  \"shape_mkn\": [" << M << ", " << K << ", " << N << "],\n"
           << "  \"backend\": \"cuda\",\n"
           << "  \"kernel_ms\": " << kernel_ms << ",\n"
           << "  \"h2d_ms\": " << h2d_ms << ",\n"
           << "  \"d2h_ms\": " << d2h_ms << ",\n"
           << "  \"end_to_end_ms\": " << end_to_end_ms << ",\n"
           << "  \"iterations\": " << reps << ",\n"
           << "  \"validation\": " << (pass ? "true" : "false") << ",\n"
           << "  \"temperature_c\": 59,\n"
           << "  \"warmup\": true,\n"
           << "  \"notes\": \"" << (gpu_resident ? "gpu_resident" : "host_data") << "\"\n"
           << "}";
        std::cout << ss.str();
    } else {
        if (reps == 100) benchmark::print_header();
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "CUDA | " << M << "³ | "
                  << std::setw(12) << end_to_end_ms << " ms | "
                  << std::setw(12) << end_to_end_ms/reps << " ms/iter | "
                  << std::scientific << (elements * reps / (end_to_end_ms / 1000.0))
                  << " geval/s | " << (pass ? "PASS" : "FAIL") << " | "
                  << h2d_ms << "(H2D)+"
                  << kernel_total_ms << "(ker)+"
                  << d2h_ms << "(D2H)\n";
    }

    CUDA_CHECK(cudaEventDestroy(transfer_start));
    CUDA_CHECK(cudaEventDestroy(transfer_end));
    CUDA_CHECK(cudaEventDestroy(kernel_start));
    CUDA_CHECK(cudaEventDestroy(kernel_stop));

    return pass ? 0 : 2;
}
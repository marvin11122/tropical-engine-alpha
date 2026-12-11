#pragma once
#include <chrono>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace benchmark {

struct Result {
    std::string backend;
    int M, K, N;
    int reps;
    double total_ms;
    double avg_ms;
    double geval_per_sec;
    bool validation_pass;
    double temperature_c;

    void print_json() const {
        std::cout << "{\n"
                  << "  \"backend\": \"" << backend << "\",\n"
                  << "  \"shape_mkxn\": {" << M << ", " << K << ", " << N << "},\n"
                  << "  \"reps\": " << reps << ",\n"
                  << "  \"total_ms\": " << std::fixed << std::setprecision(6) << total_ms << ",\n"
                  << "  \"avg_ms\": " << std::fixed << std::setprecision(6) << avg_ms << ",\n"
                  << "  \"geval_per_sec\": " << std::scientific << geval_per_sec << ",\n"
                  << "  \"validation_pass\": " << (validation_pass ? "true" : "false") << ",\n"
                  << "  \"temperature_c\": " << std::fixed << temperature_c << "\n"
                  << "}\n";
    }

    void print_table() const {
        std::cout << std::fixed << std::setprecision(6);
        std::cout << backend << " | " << M << "³ | "
                  << std::setw(12) << total_ms << " ms | "
                  << std::setw(12) << avg_ms << " ms/iter | "
                  << std::scientific << geval_per_sec << " geval/s | "
                  << (validation_pass ? "PASS" : "FAIL") << " | "
                  << std::fixed << temperature_c << "°C\n";
    }

    std::string to_json() const {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(6);
        ss << "{\n"
           << "  \"shape_mkn\": [" << M << ", " << K << ", " << N << "],\n"
           << "  \"backend\": \"" << backend << "\",\n"
           << "  \"kernel_ms\": " << total_ms << ",\n"
           << "  \"h2d_ms\": 0.0,\n"
           << "  \"d2h_ms\": 0.0,\n"
           << "  \"end_to_end_ms\": " << total_ms << ",\n"
           << "  \"iterations\": " << reps << ",\n"
           << "  \"validation\": " << (validation_pass ? "true" : "false") << ",\n"
           << "  \"temperature_c\": " << temperature_c << ",\n"
           << "  \"warmup\": true,\n"
           << "  \"notes\": \"\"\n"
           << "}";
        return ss.str();
    }
};

inline std::vector<int8_t> random_int8(size_t n, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-128, 127);
    std::vector<int8_t> data(n);
    for (auto& x : data) x = static_cast<int8_t>(dist(rng));
    return data;
}

template<typename MatMulFunc>
Result benchmark_matmul(const std::string& backend,
                        int M, int K, int N,
                        int reps,
                        MatMulFunc matmul,
                        void (*reference)(const int8_t*, const int8_t*, int16_t*, int, int, int),
                        double temperature = 0.0) {

    std::mt19937 rng(0x5eed1234);

    auto A = random_int8(static_cast<size_t>(M) * K, rng);
    auto B = random_int8(static_cast<size_t>(K) * N, rng);
    std::vector<int16_t> ref(static_cast<size_t>(M) * N);
    std::vector<int16_t> out(static_cast<size_t>(M) * N);

    reference(A.data(), B.data(), ref.data(), M, K, N);

    // Warm-up
    for (int i = 0; i < 5; ++i) {
        matmul(A.data(), B.data(), out.data(), M, K, N);
    }

    // Timing
    const auto start = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < reps; ++r) {
        matmul(A.data(), B.data(), out.data(), M, K, N);
    }
    const auto stop = std::chrono::high_resolution_clock::now();

    const double total_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double geval = static_cast<double>(M) * N * K * reps;

    const bool pass = (out == ref);

    return Result{
        backend, M, K, N, reps,
        total_ms, total_ms / reps,
        geval / (total_ms / 1000.0),
        pass, temperature
    };
}

inline void print_header() {
    std::cout << std::left
              << std::setw(15) << "Backend" << " | "
              << std::setw(5) << "Size" << " | "
              << std::setw(12) << "Total(ms)" << " | "
              << std::setw(12) << "Avg(ms)" << " | "
              << std::setw(12) << "GigaEval/s" << " | "
              << std::setw(7) << "Status" << " | "
              << "Temp\n";
    std::cout << std::string(85, '-') << "\n";
}

} // namespace benchmark
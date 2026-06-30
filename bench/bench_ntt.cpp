#include "qingming_g64_ntt.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#define BENCH_HIP_CHECK(cmd) do { \
    hipError_t e = (cmd); \
    if (e != hipSuccess) { \
        std::cerr << "[FAIL] HIP error at " << __FILE__ << ":" << __LINE__ \
                  << ": " << hipGetErrorString(e) << std::endl; \
        std::exit(1); \
    } \
} while (0)

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t to_field(uint64_t x) {
    constexpr uint64_t P = QINGMING_G64_NTT_PRIME;
    if (x >= P) x -= P;
    if (x >= P) x %= P;
    return x;
}

static void require_success(qingming_status st, const char* what) {
    if (st != QINGMING_SUCCESS) {
        std::cerr << "[FAIL] " << what << ": "
                  << qingming_g64_ntt_status_string(st) << std::endl;
        std::exit(1);
    }
}

static double median(std::vector<double> xs) {
    std::sort(xs.begin(), xs.end());
    if (xs.empty()) return 0.0;
    size_t n = xs.size();
    return (n % 2) ? xs[n / 2] : 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
}

static double percentile(std::vector<double> xs, double p) {
    std::sort(xs.begin(), xs.end());
    if (xs.empty()) return 0.0;
    size_t idx = static_cast<size_t>((xs.size() - 1) * p);
    return xs[idx];
}

static void print_stats(const char* title, const std::vector<double>& ms) {
    std::cout << "\n" << title << ":\n";
    std::cout << "  median_ms: " << median(ms) << "\n";
    std::cout << "  p90_ms:    " << percentile(ms, 0.90) << "\n";
    std::cout << "  min_ms:    " << *std::min_element(ms.begin(), ms.end()) << "\n";
    std::cout << "  max_ms:    " << *std::max_element(ms.begin(), ms.end()) << "\n";
}

int main(int argc, char** argv) {
    int runs = 20;
    int warmup = 5;
    std::string mode = "host";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--runs" && i + 1 < argc) {
            runs = std::atoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: bench_ntt [--runs N] [--warmup N] [--mode host|device|both]\n";
            return 0;
        }
    }

    if (runs <= 0) runs = 20;
    if (warmup < 0) warmup = 0;

    constexpr int N = QINGMING_G64_NTT_N;
    constexpr size_t DATA_BYTES = static_cast<size_t>(N) * sizeof(uint64_t);

    std::vector<uint64_t> input(N);
    std::vector<uint64_t> output(N);

    for (int i = 0; i < N; ++i) {
        input[i] = to_field(splitmix64(static_cast<uint64_t>(i)));
    }

    qingming_g64_ntt_context* ctx = nullptr;

    std::cout << "Qingming G64 NTT Benchmark\n";
    std::cout << "Field: Goldilocks / G64\n";
    std::cout << "Prime: 2^64 - 2^32 + 1\n";
    std::cout << "N: " << N << " = 2^" << QINGMING_G64_NTT_LOG_N << "\n";
    std::cout << "Warmup: " << warmup << "\n";
    std::cout << "Runs: " << runs << "\n";
    std::cout << "Mode: " << mode << "\n";

    require_success(qingming_g64_ntt_create(&ctx, 1), "create context");

    if (mode == "host" || mode == "both") {
        std::cout << "\n[host mode] includes H2D + GPU NTT + D2H + stream sync.\n";

        for (int i = 0; i < warmup; ++i) {
            require_success(qingming_g64_ntt_forward(ctx, 0, input.data(), output.data()), "warmup host forward");
        }

        std::vector<double> forward_ms;
        forward_ms.reserve(runs);

        for (int i = 0; i < runs; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            require_success(qingming_g64_ntt_forward(ctx, 0, input.data(), output.data()), "host forward NTT");
            auto t1 = std::chrono::high_resolution_clock::now();

            forward_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        print_stats("Forward NTT host-to-host", forward_ms);
    }

    if (mode == "device" || mode == "both") {
        std::cout << "\n[device mode] excludes per-run H2D/D2H.\n";
        std::cout << "[device mode] includes device-to-device staging copies, GPU NTT kernels, API overhead, and stream sync.\n";

        uint64_t* d_in = nullptr;
        uint64_t* d_out = nullptr;

        BENCH_HIP_CHECK(hipMalloc(&d_in, DATA_BYTES));
        BENCH_HIP_CHECK(hipMalloc(&d_out, DATA_BYTES));
        BENCH_HIP_CHECK(hipMemcpy(d_in, input.data(), DATA_BYTES, hipMemcpyHostToDevice));

        for (int i = 0; i < warmup; ++i) {
            require_success(qingming_g64_ntt_forward_device(ctx, 0, d_in, d_out), "warmup device forward");
            require_success(qingming_g64_ntt_sync(ctx, 0), "warmup device sync");
        }

        std::vector<double> forward_ms;
        forward_ms.reserve(runs);

        for (int i = 0; i < runs; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();

            require_success(qingming_g64_ntt_forward_device(ctx, 0, d_in, d_out), "device forward NTT");
            require_success(qingming_g64_ntt_sync(ctx, 0), "device sync");

            auto t1 = std::chrono::high_resolution_clock::now();
            forward_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        print_stats("Forward NTT device-only", forward_ms);

        BENCH_HIP_CHECK(hipFree(d_in));
        BENCH_HIP_CHECK(hipFree(d_out));
    }

    require_success(qingming_g64_ntt_destroy(ctx), "destroy context");
    return 0;
}

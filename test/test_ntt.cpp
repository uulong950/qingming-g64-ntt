#include "qingming_g64_ntt.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

static constexpr uint64_t GOLDILOCKS_PRIME_CPU = QINGMING_G64_NTT_PRIME;

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t cpu_add(uint64_t a, uint64_t b) {
    uint64_t res = a + b;
    if (res < a) res += 0xFFFFFFFFULL;
    if (res >= GOLDILOCKS_PRIME_CPU) res -= GOLDILOCKS_PRIME_CPU;
    return res;
}

static uint64_t cpu_sub(uint64_t a, uint64_t b) {
    uint64_t res = a - b;
    if (a < b) res -= 0xFFFFFFFFULL;
    return res;
}

static uint64_t cpu_mul(uint64_t a, uint64_t b) {
    unsigned __int128 prod = static_cast<unsigned __int128>(a) * b;
    return static_cast<uint64_t>(prod % GOLDILOCKS_PRIME_CPU);
}

static uint64_t cpu_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1;
    while (exp > 0) {
        if (exp & 1) res = cpu_mul(res, base);
        base = cpu_mul(base, base);
        exp >>= 1;
    }
    return res;
}

static uint64_t cpu_inv(uint64_t x) {
    return cpu_pow(x, GOLDILOCKS_PRIME_CPU - 2);
}

static uint64_t to_field(uint64_t x) {
    if (x >= GOLDILOCKS_PRIME_CPU) x -= GOLDILOCKS_PRIME_CPU;
    if (x >= GOLDILOCKS_PRIME_CPU) x %= GOLDILOCKS_PRIME_CPU;
    return x;
}

static void require_success(qingming_status st, const char* what) {
    if (st != QINGMING_SUCCESS) {
        std::cerr << "[FAIL] " << what << ": "
                  << qingming_g64_ntt_status_string(st) << std::endl;
        std::exit(1);
    }
}

static unsigned choose_threads(unsigned requested) {
    if (requested > 0) return requested;
    unsigned hc = std::thread::hardware_concurrency();
    return hc == 0 ? 1 : hc;
}

/*
 * Independent CPU reference NTT.
 *
 * This intentionally does not reuse the GPU 3D decomposition.
 * It is a standard radix-2 iterative Cooley-Tukey NTT:
 *
 *   bit-reversal permutation
 *   staged butterflies
 *
 * The output is natural-order NTT output under:
 *
 *   omega = 7^((p - 1) / N)
 *
 * This is slower than the GPU path, but it is valuable as an independent
 * correctness oracle on CPUs such as Ryzen 9 9950X.
 */
static void cpu_reference_ntt_inplace(std::vector<uint64_t>& a, bool inverse, unsigned num_threads) {
    const size_t n = a.size();

    // Bit-reversal permutation.
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

    uint64_t omega = cpu_pow(7ULL, 0xFFFFFFFF00000000ULL / static_cast<uint64_t>(n));
    if (inverse) omega = cpu_inv(omega);

    num_threads = choose_threads(num_threads);

    for (size_t len = 2; len <= n; len <<= 1) {
        uint64_t wlen = cpu_pow(omega, static_cast<uint64_t>(n / len));
        size_t half = len >> 1;
        size_t block_count = n / len;

        auto worker = [&](size_t begin_block, size_t end_block) {
            for (size_t b = begin_block; b < end_block; ++b) {
                size_t i = b * len;
                uint64_t w = 1;
                for (size_t j = 0; j < half; ++j) {
                    uint64_t u = a[i + j];
                    uint64_t v = cpu_mul(a[i + j + half], w);
                    a[i + j] = cpu_add(u, v);
                    a[i + j + half] = cpu_sub(u, v);
                    w = cpu_mul(w, wlen);
                }
            }
        };

        unsigned active_threads = static_cast<unsigned>(std::min<size_t>(num_threads, block_count));
        if (active_threads <= 1 || block_count < 2) {
            worker(0, block_count);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(active_threads);

            size_t per_thread = (block_count + active_threads - 1) / active_threads;
            for (unsigned t = 0; t < active_threads; ++t) {
                size_t begin = static_cast<size_t>(t) * per_thread;
                size_t end = std::min(block_count, begin + per_thread);
                if (begin < end) threads.emplace_back(worker, begin, end);
            }
            for (auto& th : threads) th.join();
        }
    }

    if (inverse) {
        uint64_t n_inv = cpu_inv(static_cast<uint64_t>(n));
        auto worker = [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) a[i] = cpu_mul(a[i], n_inv);
        };

        unsigned active_threads = choose_threads(num_threads);
        size_t per_thread = (n + active_threads - 1) / active_threads;
        std::vector<std::thread> threads;
        threads.reserve(active_threads);

        for (unsigned t = 0; t < active_threads; ++t) {
            size_t begin = static_cast<size_t>(t) * per_thread;
            size_t end = std::min(n, begin + per_thread);
            if (begin < end) threads.emplace_back(worker, begin, end);
        }
        for (auto& th : threads) th.join();
    }
}

static int compare_vectors(
    const std::vector<uint64_t>& expected,
    const std::vector<uint64_t>& got,
    const char* label,
    int max_print = 10
) {
    if (expected.size() != got.size()) {
        std::cerr << "[FAIL] " << label << ": size mismatch" << std::endl;
        return -1;
    }

    int mismatch_count = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != got[i]) {
            if (mismatch_count < max_print) {
                std::cerr << "Mismatch at " << i
                          << ": expected=" << expected[i]
                          << ", got=" << got[i] << std::endl;
            }
            ++mismatch_count;
        }
    }

    if (mismatch_count != 0) {
        std::cerr << "[FAIL] " << label << " mismatch_count=" << mismatch_count << std::endl;
    }
    return mismatch_count;
}

static bool run_roundtrip_test(qingming_g64_ntt_context* ctx) {
    constexpr int N = QINGMING_G64_NTT_N;

    std::vector<uint64_t> input(N);
    std::vector<uint64_t> transformed(N);
    std::vector<uint64_t> recovered(N);

    for (int i = 0; i < N; ++i) {
        input[i] = to_field(splitmix64(static_cast<uint64_t>(i)));
    }

    require_success(qingming_g64_ntt_forward(ctx, 0, input.data(), transformed.data()), "forward NTT");
    require_success(qingming_g64_ntt_inverse(ctx, 0, transformed.data(), recovered.data()), "inverse NTT");

    int mismatches = compare_vectors(input, recovered, "GPU NTT/iNTT roundtrip");
    if (mismatches == 0) {
        std::cout << "[PASS] GPU NTT/iNTT roundtrip" << std::endl;
        return true;
    }

    return false;
}

static bool run_delta_test(qingming_g64_ntt_context* ctx) {
    constexpr int N = QINGMING_G64_NTT_N;

    std::vector<uint64_t> input(N, 0);
    std::vector<uint64_t> transformed(N);

    input[0] = 1;

    require_success(qingming_g64_ntt_forward(ctx, 0, input.data(), transformed.data()), "delta forward NTT");

    int mismatch_count = 0;
    for (int i = 0; i < N; ++i) {
        if (transformed[i] != 1) {
            if (mismatch_count < 10) {
                std::cerr << "Delta mismatch at " << i
                          << ": expected=1, got=" << transformed[i] << std::endl;
            }
            ++mismatch_count;
        }
    }

    if (mismatch_count == 0) {
        std::cout << "[PASS] Delta vector forward NTT: NTT([1,0,...,0]) == all ones" << std::endl;
        return true;
    }

    std::cerr << "[FAIL] Delta vector forward NTT mismatch_count=" << mismatch_count << std::endl;
    return false;
}

static bool run_padded_fixed_domain_tests(qingming_g64_ntt_context* ctx) {
    constexpr int N = QINGMING_G64_NTT_N;

    /*
     * Fixed-domain padded protocol test.
     *
     * The GPU operator is specialized for N = 2^24. For any logical length
     * L <= N, users can place the L input coefficients in the first L slots,
     * zero-fill the remaining N - L slots, and run the same fixed NTT.
     *
     * This is not the same as a native length-L NTT. It is an N=2^24 NTT of
     * a zero-padded polynomial/vector, which is exactly the intended fixed
     * operator protocol for STARK/LDE-style pipelines.
     */
    const std::vector<int> logical_sizes = {
        1,
        2,
        3,
        7,
        16,
        255,
        256,
        257,
        1024,
        (1 << 16) - 1,
        (1 << 16),
        (1 << 20) + 123,
        (1 << 23),
        N
    };

    std::vector<uint64_t> input(N);
    std::vector<uint64_t> transformed(N);
    std::vector<uint64_t> recovered(N);

    for (int logical_size : logical_sizes) {
        std::fill(input.begin(), input.end(), 0);
        std::fill(transformed.begin(), transformed.end(), 0);
        std::fill(recovered.begin(), recovered.end(), 0);

        for (int i = 0; i < logical_size; ++i) {
            input[i] = to_field(splitmix64(0x51554C4FULL ^ static_cast<uint64_t>(logical_size) ^ static_cast<uint64_t>(i)));
        }

        require_success(qingming_g64_ntt_forward(ctx, 0, input.data(), transformed.data()), "padded forward NTT");
        require_success(qingming_g64_ntt_inverse(ctx, 0, transformed.data(), recovered.data()), "padded inverse NTT");

        int mismatch_count = 0;

        for (int i = 0; i < logical_size; ++i) {
            if (recovered[i] != input[i]) {
                if (mismatch_count < 10) {
                    std::cerr << "Padded mismatch at logical_size=" << logical_size
                              << ", index=" << i
                              << ": expected=" << input[i]
                              << ", got=" << recovered[i] << std::endl;
                }
                ++mismatch_count;
            }
        }

        for (int i = logical_size; i < N; ++i) {
            if (recovered[i] != 0) {
                if (mismatch_count < 10) {
                    std::cerr << "Padding tail mismatch at logical_size=" << logical_size
                              << ", index=" << i
                              << ": expected=0, got=" << recovered[i] << std::endl;
                }
                ++mismatch_count;
            }
        }

        if (mismatch_count != 0) {
            std::cerr << "[FAIL] Fixed-domain padded protocol logical_size="
                      << logical_size << ", mismatch_count=" << mismatch_count << std::endl;
            return false;
        }

        std::cout << "[PASS] Fixed-domain padded protocol, logical_size="
                  << logical_size << " padded_to=" << N << std::endl;
    }

    return true;
}

static bool run_cpu_reference_test(qingming_g64_ntt_context* ctx, unsigned cpu_threads) {
    constexpr int N = QINGMING_G64_NTT_N;

    std::cout << "\n[CPU reference] Full-size independent CPU reference enabled." << std::endl;
    std::cout << "[CPU reference] This computes a standard radix-2 CPU NTT for N = 2^24." << std::endl;
    std::cout << "[CPU reference] This may take seconds to minutes depending on CPU and compiler flags." << std::endl;
    std::cout << "[CPU reference] Threads: " << choose_threads(cpu_threads) << std::endl;

    std::vector<uint64_t> input(N);
    std::vector<uint64_t> gpu_out(N);

    for (int i = 0; i < N; ++i) {
        input[i] = to_field(splitmix64(static_cast<uint64_t>(i)));
    }

    require_success(qingming_g64_ntt_forward(ctx, 0, input.data(), gpu_out.data()), "GPU forward NTT");

    std::vector<uint64_t> cpu_out = input;

    auto t0 = std::chrono::high_resolution_clock::now();
    cpu_reference_ntt_inplace(cpu_out, false, cpu_threads);
    auto t1 = std::chrono::high_resolution_clock::now();

    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[CPU reference] CPU forward NTT time: " << cpu_ms << " ms" << std::endl;

    int mismatches = compare_vectors(cpu_out, gpu_out, "GPU forward NTT vs independent CPU reference");
    if (mismatches == 0) {
        std::cout << "[PASS] GPU forward NTT matches independent CPU reference" << std::endl;
        return true;
    }

    return false;
}

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n\n"
              << "Options:\n"
              << "  --roundtrip-only       Run only GPU NTT/iNTT roundtrip\n"
              << "  --delta                Run delta vector test\n"
              << "  --padded               Run fixed-domain padded protocol tests\n"
              << "  --no-padded            Skip fixed-domain padded protocol tests\n"
              << "  --cpu-reference        Run full independent CPU reference comparison\n"
              << "  --threads N            CPU reference thread count, default = hardware_concurrency\n"
              << "  --help, -h             Show this help\n\n"
              << "Default:\n"
              << "  roundtrip + delta + fixed-domain padded protocol tests\n\n"
              << "Strong validation:\n"
              << "  " << prog << " --cpu-reference --threads 32\n";
}

int main(int argc, char** argv) {
    bool run_roundtrip = true;
    bool run_delta = true;
    bool run_cpu_ref = false;
    bool run_padded = true;
    unsigned cpu_threads = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--roundtrip-only") {
            run_roundtrip = true;
            run_delta = false;
            run_padded = false;
            run_cpu_ref = false;
        } else if (arg == "--delta") {
            run_delta = true;
        } else if (arg == "--padded") {
            run_padded = true;
        } else if (arg == "--no-padded") {
            run_padded = false;
        } else if (arg == "--cpu-reference") {
            run_cpu_ref = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            cpu_threads = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            print_usage(argv[0]);
            return 1;
        }
    }

    std::cout << "Qingming G64 NTT correctness test" << std::endl;
    std::cout << "N = " << QINGMING_G64_NTT_N
              << " = 2^" << QINGMING_G64_NTT_LOG_N << std::endl;

    qingming_g64_ntt_context* ctx = nullptr;
    require_success(qingming_g64_ntt_create(&ctx, 1), "create context");

    bool ok = true;

    if (run_roundtrip) ok = run_roundtrip_test(ctx) && ok;
    if (run_delta) ok = run_delta_test(ctx) && ok;
    if (run_padded) ok = run_padded_fixed_domain_tests(ctx) && ok;
    if (run_cpu_ref) ok = run_cpu_reference_test(ctx, cpu_threads) && ok;

    require_success(qingming_g64_ntt_destroy(ctx), "destroy context");

    if (!ok) return 1;

    std::cout << "[PASS] All selected tests passed" << std::endl;
    return 0;
}

#include "qingming_g64_ntt.h"
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

static void require_success(qingming_status st, const char* what) {
    if (st != QINGMING_SUCCESS) {
        std::cerr << "[FAIL] " << what << ": " << qingming_g64_ntt_status_string(st) << std::endl;
        std::exit(1);
    }
}

int main() {
    constexpr int N = QINGMING_G64_NTT_N;

    std::vector<uint64_t> input(N);
    std::vector<uint64_t> transformed(N);
    std::vector<uint64_t> recovered(N);

    for (int i = 0; i < N; ++i) input[i] = static_cast<uint64_t>(i + 1);

    qingming_g64_ntt_context* ctx = nullptr;
    require_success(qingming_g64_ntt_create(&ctx, 1), "create context");
    require_success(qingming_g64_ntt_forward(ctx, 0, input.data(), transformed.data()), "forward NTT");
    require_success(qingming_g64_ntt_inverse(ctx, 0, transformed.data(), recovered.data()), "inverse NTT");

    bool ok = true;
    for (int i = 0; i < N; ++i) {
        if (input[i] != recovered[i]) {
            std::cerr << "Mismatch at " << i
                      << ": input=" << input[i]
                      << ", recovered=" << recovered[i] << std::endl;
            ok = false;
            break;
        }
    }

    require_success(qingming_g64_ntt_destroy(ctx), "destroy context");

    std::cout << "Roundtrip: " << (ok ? "PASS" : "FAIL") << std::endl;
    return ok ? 0 : 1;
}

#pragma once

#include <array>
#include <cstdint>
#include <random>

namespace ldt {

struct AllocRequest {
    int state;          // 1..4
    std::size_t size;   // bytes (8..65536, mult of 8)
    int lifetime;       // alloc steps until deallocation
};

class WorkloadGen {
public:
    static constexpr int kStates = 4;
    static constexpr std::size_t kMinSize = 8;
    static constexpr std::size_t kMaxSize = 65536;
    static constexpr int kMaxLifetime = 4096;

    using Matrix4 = std::array<std::array<double, kStates>, kStates>;

    explicit WorkloadGen(uint64_t seed)
        : rng_(seed), uniform_(0.0, 1.0), state_(0) {
        // Default transition matrix (paper §6.1).
        P_ = Matrix4{{
            {0.99, 0.005, 0.003, 0.002},
            {0.002, 0.99, 0.005, 0.003},
            {0.003, 0.002, 0.99, 0.005},
            {0.005, 0.003, 0.002, 0.99}
        }};

        // Per-state size LogNormal(mu, sigma) and lifetime Geometric(p).
        size_dists_ = {
            std::lognormal_distribution<double>(8.0, 1.5),  // Init
            std::lognormal_distribution<double>(5.0, 0.5),  // Steady
            std::lognormal_distribution<double>(6.0, 0.3),  // Burst
            std::lognormal_distribution<double>(4.0, 1.0),  // Cleanup
        };
        life_dists_ = {
            std::geometric_distribution<int>(0.01),
            std::geometric_distribution<int>(0.10),
            std::geometric_distribution<int>(0.05),
            std::geometric_distribution<int>(0.50),
        };
    }

    AllocRequest next() {
        // Step Markov chain.
        const double u = uniform_(rng_);
        double cum = 0.0;
        int next_state = state_;
        for (int j = 0; j < kStates; ++j) {
            cum += P_[state_][j];
            if (u <= cum) { next_state = j; break; }
        }
        state_ = next_state;

        // Sample size, clamp + round to multiple of 8.
        double raw = size_dists_[state_](rng_);
        if (raw < static_cast<double>(kMinSize)) raw = static_cast<double>(kMinSize);
        if (raw > static_cast<double>(kMaxSize)) raw = static_cast<double>(kMaxSize);
        std::size_t s = static_cast<std::size_t>(raw);
        s = (s + 7) & ~static_cast<std::size_t>(7);
        if (s < kMinSize) s = kMinSize;
        if (s > kMaxSize) s = kMaxSize;

        // Sample lifetime, clamp.
        int d = life_dists_[state_](rng_) + 1;  // shift so d >= 1
        if (d < 1) d = 1;
        if (d > kMaxLifetime - 1) d = kMaxLifetime - 1;

        return {state_ + 1, s, d};
    }

    int current_state() const { return state_ + 1; }

private:
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> uniform_;
    int state_;  // 0-indexed internally
    Matrix4 P_;
    std::array<std::lognormal_distribution<double>, kStates> size_dists_;
    std::array<std::geometric_distribution<int>, kStates> life_dists_;
};

}  // namespace ldt

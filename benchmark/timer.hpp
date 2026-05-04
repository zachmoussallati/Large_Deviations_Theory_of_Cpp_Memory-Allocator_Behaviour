#pragma once

#include <chrono>
#include <cstdint>

#if defined(_MSC_VER)
    #include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
    #include <x86intrin.h>
#endif

namespace ldt {

inline uint64_t rdtsc_now() noexcept {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    return static_cast<uint64_t>(__rdtsc());
#else
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
#endif
}

class TscCalibrator {
public:
    TscCalibrator() {
        const auto t_start = std::chrono::steady_clock::now();
        const uint64_t c_start = rdtsc_now();
        while (true) {
            auto now = std::chrono::steady_clock::now();
            if (now - t_start >= std::chrono::milliseconds(100)) {
                const uint64_t c_end = rdtsc_now();
                const auto t_elapsed_ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(now - t_start).count();
                const uint64_t c_elapsed = c_end - c_start;
                if (c_elapsed == 0) {
                    ns_per_tick_ = 1.0;
                } else {
                    ns_per_tick_ = static_cast<double>(t_elapsed_ns) /
                                   static_cast<double>(c_elapsed);
                }
                break;
            }
        }
    }

    double ticks_to_ns(uint64_t ticks) const noexcept {
        return static_cast<double>(ticks) * ns_per_tick_;
    }

    double ns_per_tick() const noexcept { return ns_per_tick_; }

private:
    double ns_per_tick_ = 1.0;
};

}  // namespace ldt

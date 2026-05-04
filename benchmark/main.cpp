// Large Deviations Theory of C++ Memory Allocator Behavior — benchmark harness.
//
// Drives a Markov-modulated allocation workload through one of four allocators,
// measuring per-allocation latency via RDTSC (or steady_clock fallback) and
// emitting CSV traces consumed by the Python analysis pipeline.

#include "allocators.hpp"
#include "timer.hpp"
#include "workload.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
    #include <windows.h>
#else
    #include <pthread.h>
    #include <sched.h>
    #include <sys/resource.h>
    #include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

void pin_to_core_zero() {
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1));
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(0, &mask);
    sched_setaffinity(0, sizeof(mask), &mask);
    setpriority(PRIO_PROCESS, 0, -10);  // best effort; needs caps
#endif
}

void pre_fault(std::size_t bytes) {
    auto* p = static_cast<volatile std::byte*>(std::malloc(bytes));
    if (!p) return;
    constexpr std::size_t page = 4096;
    for (std::size_t i = 0; i < bytes; i += page) p[i] = std::byte{0};
    std::free(const_cast<std::byte*>(p));
}

template <class Alloc>
void warmup(Alloc& alloc, int n) {
    for (int i = 0; i < n; ++i) {
        void* p = alloc.allocate(64);
        alloc.deallocate(p, 64);
    }
}

struct PendingRing {
    // Indexed deallocation slots: slot k holds the frees due at allocation-step k.
    std::vector<std::vector<std::pair<void*, std::size_t>>> slots;
    int size;

    explicit PendingRing(int n) : slots(n), size(n) {}

    void schedule(int step, void* p, std::size_t s) {
        slots[step % size].emplace_back(p, s);
    }

    template <class Alloc>
    void fire(int step, Alloc& alloc) {
        auto& bucket = slots[step % size];
        for (auto& [p, s] : bucket) alloc.deallocate(p, s);
        bucket.clear();
    }

    template <class Alloc>
    void drain(Alloc& alloc) {
        for (auto& bucket : slots) {
            for (auto& [p, s] : bucket) alloc.deallocate(p, s);
            bucket.clear();
        }
    }
};

template <class Alloc>
void run_one(const std::string& alloc_name, int M, int N,
             const fs::path& out_dir, const ldt::TscCalibrator& cal) {
    fs::create_directories(out_dir);
    fs::path lat_path = out_dir / (alloc_name + "_latencies.csv");
    fs::path sum_path = out_dir / (alloc_name + "_summary.csv");

    std::FILE* lat_fp = std::fopen(lat_path.string().c_str(), "w");
    std::FILE* sum_fp = std::fopen(sum_path.string().c_str(), "w");
    if (!lat_fp || !sum_fp) {
        std::fprintf(stderr, "failed to open output files for %s\n", alloc_name.c_str());
        if (lat_fp) std::fclose(lat_fp);
        if (sum_fp) std::fclose(sum_fp);
        return;
    }

    std::fprintf(lat_fp, "run_id,allocation_index,markov_state,alloc_size,latency_ns\n");
    std::fprintf(sum_fp, "run_id,total_latency_ns,mean_latency_ns,max_latency_ns\n");

    constexpr std::uint64_t kBaseSeed = 0xC0FFEE0123456789ULL;

    // Buffer for fast CSV output: ~1MB.
    std::vector<char> buf(1 << 20);
    std::setvbuf(lat_fp, buf.data(), _IOFBF, buf.size());

    for (int run = 0; run < M; ++run) {
        std::fprintf(stderr, "[%s] run %d/%d\n", alloc_name.c_str(), run + 1, M);
        std::fflush(stderr);

        Alloc alloc;
        ldt::WorkloadGen wl(kBaseSeed ^ static_cast<std::uint64_t>(run) * 0x9E3779B97F4A7C15ULL);
        warmup(alloc, 10000);

        PendingRing ring(ldt::WorkloadGen::kMaxLifetime);
        double total_latency = 0.0;
        double max_latency = 0.0;

        for (int n = 0; n < N; ++n) {
            // Fire any deallocations scheduled for this step.
            ring.fire(n, alloc);

            ldt::AllocRequest req = wl.next();

            const std::uint64_t t0 = ldt::rdtsc_now();
            void* p = alloc.allocate(req.size);
            const std::uint64_t t1 = ldt::rdtsc_now();

            const double latency_ns = cal.ticks_to_ns(t1 - t0);
            total_latency += latency_ns;
            if (latency_ns > max_latency) max_latency = latency_ns;

            // Schedule deallocation for step n + d (clamped < kMaxLifetime).
            ring.schedule(n + req.lifetime, p, req.size);

            std::fprintf(lat_fp, "%d,%d,%d,%zu,%.2f\n",
                         run, n, req.state, req.size, latency_ns);
        }

        ring.drain(alloc);

        const double mean_latency = total_latency / static_cast<double>(N);
        std::fprintf(sum_fp, "%d,%.2f,%.4f,%.2f\n",
                     run, total_latency, mean_latency, max_latency);
        std::fflush(lat_fp);
        std::fflush(sum_fp);
    }

    std::fclose(lat_fp);
    std::fclose(sum_fp);
}

void usage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s --allocator {std|pool|arena|pmr|all} "
        "[--runs M] [--allocs N] [--out DIR] [--full]\n", prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string which = "all";
    int M = 10;
    int N = 100000;
    std::string out_dir = "data";
    bool full = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* /*flag*/) -> const char* {
            if (i + 1 >= argc) { usage(argv[0]); std::exit(2); }
            return argv[++i];
        };
        if (a == "--allocator")     which = need("--allocator");
        else if (a == "--runs")     M = std::atoi(need("--runs"));
        else if (a == "--allocs")   N = std::atoi(need("--allocs"));
        else if (a == "--out")      out_dir = need("--out");
        else if (a == "--full")     full = true;
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }

    if (full) { M = 200; N = 1'000'000; }

    pin_to_core_zero();
    pre_fault(64ULL * 1024 * 1024);

    std::fprintf(stderr, "calibrating TSC...\n");
    ldt::TscCalibrator cal;
    std::fprintf(stderr, "ns/tick = %.6f\n", cal.ns_per_tick());

    fs::path out(out_dir);

    auto run_named = [&](const std::string& name) {
        if (name == "std")        run_one<ldt::StdAllocator>("std", M, N, out, cal);
        else if (name == "pool")  run_one<ldt::PoolAllocator>("pool", M, N, out, cal);
        else if (name == "arena") run_one<ldt::ArenaAllocator>("arena", M, N, out, cal);
        else if (name == "pmr")   run_one<ldt::PmrMonotonic>("pmr", M, N, out, cal);
        else { std::fprintf(stderr, "unknown allocator: %s\n", name.c_str()); std::exit(2); }
    };

    if (which == "all") {
        for (auto& n : {std::string("std"), std::string("pool"),
                        std::string("arena"), std::string("pmr")}) {
            run_named(n);
        }
    } else {
        run_named(which);
    }

    std::fprintf(stderr, "done. output: %s\n", out.string().c_str());
    return 0;
}

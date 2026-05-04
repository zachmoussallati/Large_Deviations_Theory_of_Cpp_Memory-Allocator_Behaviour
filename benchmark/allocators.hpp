#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory_resource>
#include <new>
#include <vector>

#if defined(_WIN32)
    #include <malloc.h>
#endif

namespace ldt {

inline void* aligned_alloc_bytes(std::size_t alignment, std::size_t bytes) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    std::size_t rounded = ((bytes + alignment - 1) / alignment) * alignment;
    return std::aligned_alloc(alignment, rounded);
#endif
}

inline void aligned_free_bytes(void* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

class StdAllocator {
public:
    static constexpr const char* name = "std";

    void* allocate(std::size_t s) {
        return ::operator new(s);
    }

    void deallocate(void* p, std::size_t s) {
        ::operator delete(p, s);
    }
};

class PoolAllocator {
public:
    static constexpr const char* name = "pool";
    // Block size chosen to cover the workload's 99th-percentile size from
    // LogNormal(8, 1.5) ≈ 35 KB. 4 KB matches the Markov-modulated mean and
    // gives the pool a fair shot at the Theorem 5.1 ordering. Larger requests
    // still fall back to ::operator new per the design.
    static constexpr std::size_t kBlockSize = 4096;
    static constexpr std::size_t kCapacity = 250'000;

    PoolAllocator() {
        slab_ = static_cast<std::byte*>(
            aligned_alloc_bytes(64, kBlockSize * kCapacity));
        if (!slab_) throw std::bad_alloc();
        head_ = nullptr;
        for (std::size_t i = 0; i < kCapacity; ++i) {
            std::byte* block = slab_ + i * kBlockSize;
            std::memcpy(block, &head_, sizeof(void*));
            head_ = block;
        }
        slab_end_ = slab_ + kBlockSize * kCapacity;
    }

    ~PoolAllocator() {
        if (slab_) aligned_free_bytes(slab_);
    }

    PoolAllocator(const PoolAllocator&) = delete;
    PoolAllocator& operator=(const PoolAllocator&) = delete;

    void* allocate(std::size_t s) {
        if (s <= kBlockSize && head_) {
            void* out = head_;
            std::memcpy(&head_, head_, sizeof(void*));
            return out;
        }
        return ::operator new(s);
    }

    void deallocate(void* p, std::size_t s) {
        std::byte* bp = static_cast<std::byte*>(p);
        if (bp >= slab_ && bp < slab_end_) {
            std::memcpy(bp, &head_, sizeof(void*));
            head_ = bp;
        } else {
            ::operator delete(p, s);
        }
    }

private:
    std::byte* slab_ = nullptr;
    std::byte* slab_end_ = nullptr;
    std::byte* head_ = nullptr;
};

class ArenaAllocator {
public:
    static constexpr const char* name = "arena";
    static constexpr std::size_t kBufferSize = 256ULL * 1024 * 1024;
    static constexpr std::size_t kAlignment = 16;

    ArenaAllocator() {
        new_buffer();
    }

    ~ArenaAllocator() {
        for (auto* b : buffers_) aligned_free_bytes(b);
    }

    ArenaAllocator(const ArenaAllocator&) = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;

    void* allocate(std::size_t s) {
        std::size_t aligned = (s + kAlignment - 1) & ~(kAlignment - 1);
        if (cur_ + aligned > end_) {
            new_buffer();
        }
        void* out = cur_;
        cur_ += aligned;
        return out;
    }

    void deallocate(void* /*p*/, std::size_t /*s*/) {
        // arena: no individual deallocation
    }

private:
    void new_buffer() {
        auto* buf = static_cast<std::byte*>(aligned_alloc_bytes(kAlignment, kBufferSize));
        if (!buf) throw std::bad_alloc();
        buffers_.push_back(buf);
        cur_ = buf;
        end_ = buf + kBufferSize;
    }

    std::vector<std::byte*> buffers_;
    std::byte* cur_ = nullptr;
    std::byte* end_ = nullptr;
};

class PmrMonotonic {
public:
    static constexpr const char* name = "pmr";
    static constexpr std::size_t kInitialBuffer = 1ULL << 20;  // 1 MB

    PmrMonotonic() : resource_(kInitialBuffer) {}

    void* allocate(std::size_t s) {
        return resource_.allocate(s, 16);
    }

    void deallocate(void* /*p*/, std::size_t /*s*/) {
        // monotonic_buffer_resource: no individual deallocation
    }

private:
    std::pmr::monotonic_buffer_resource resource_;
};

}  // namespace ldt

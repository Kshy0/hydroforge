// LICENSE HEADER MANAGED BY add-license-header
// Copyright (c) 2025 Shengyu Kang (Wuhan University)
// Licensed under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0
//
#pragma once

// CUDA side of hydroforge.kernels.slots: a warp keeps its column arrays in a
// slot of a workspace instead of on the thread stack. The threads of a warp read
// one level with one access, and every offset inside a column is a constant.
#if defined(__HIPCC_RTC__)
#error "slots.cuh is written for the 32 lanes of an NVIDIA warp; an AMD wave has 32 or 64 lanes and 64-bit masks"
#endif
namespace hydroforge {

constexpr int slot_lanes = 32;

// The slot of a warp, held while the object lives; Words elements per thread.
// A warp that finds every slot taken waits for a running one to finish.
template<class T, int64_t Words> class ColumnSlot {
    int32_t* const taken;
    const uint32_t lanes;
    int slot = 0;

    // Warps take the threads of a block in turn, x first, whatever its shape.
    __device__ __forceinline__ int lane() const {
        return (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) % slot_lanes;
    }
    __device__ __forceinline__ bool leads() const { return lane() == __ffs(lanes) - 1; }

public:
    T* column;

    __device__ __forceinline__ ColumnSlot(T* scratch, int32_t* taken, int64_t slots)
        : taken(taken), lanes(__activemask()) {
        if (leads()) {
            slot = int((int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / slot_lanes % slots);
            while (atomicExch(taken + slot, 1) != 0) {
                // Look for a free slot without writing to the claims of others.
                do slot = slot + 1 < slots ? slot + 1 : 0;
                while (*const_cast<const volatile int32_t*>(taken + slot) != 0);
            }
        }
        slot = __shfl_sync(lanes, slot, __ffs(lanes) - 1);
        __threadfence();
        column = scratch + slot * Words * slot_lanes + lane();
    }
    __device__ __forceinline__ ~ColumnSlot() {
        // Every write of the warp lands before the next owner's.
        __threadfence();
        __syncwarp(lanes);
        if (leads()) atomicExch(taken + slot, 0);
    }
    ColumnSlot(const ColumnSlot&) = delete;
    ColumnSlot& operator=(const ColumnSlot&) = delete;
};

// One array over the levels of a column: in a slot, or on the stack with one
// lane.
template<class T, int Lanes = slot_lanes> struct LevelView {
    T* base = nullptr;
    __device__ __forceinline__ T& operator[](int level) const { return base[int64_t(level) * Lanes]; }
    __device__ __forceinline__ explicit operator bool() const { return base != nullptr; }
};

// Consecutive arrays of Size entries each.
template<class T, int Size, int Lanes = slot_lanes> struct LevelArrays {
    T* base = nullptr;
    __device__ __forceinline__ LevelArrays from(int array) const {
        return {base + int64_t(array) * Size * Lanes};
    }
    __device__ __forceinline__ LevelView<T, Lanes> operator[](int array) const { return {from(array).base}; }
};

// Hands out arrays of Size entries. A Frame returns the arrays taken in its
// scope, so stages that follow each other share them.
template<class T, int Size, int Lanes = slot_lanes> struct ColumnScratch {
    using View = LevelView<T, Lanes>;
    T* const base;
    const int capacity;
    int used = 0;

    struct Frame {
        ColumnScratch& scratch;
        const int used;
        __device__ __forceinline__ explicit Frame(ColumnScratch& scratch) : scratch(scratch), used(scratch.used) {}
        __device__ __forceinline__ ~Frame() { scratch.used = used; }
    };

    __device__ __forceinline__ ColumnScratch(T* base, int capacity) : base(base), capacity(capacity) {}
    __device__ __forceinline__ LevelArrays<T, Size, Lanes> arrays(int count) {
        const LevelArrays<T, Size, Lanes> result{base + int64_t(used) * Size * Lanes};
        used += count;
        // Constant once inlined: only a scratch declared too small traps.
        if (used > capacity) __trap();
        return result;
    }
    __device__ __forceinline__ View array() { return arrays(1)[0]; }
    __device__ __forceinline__ View zeros() {
        const View result = array();
        for (int level = 0; level < Size; ++level) result[level] = T(0);
        return result;
    }
};

} // namespace hydroforge

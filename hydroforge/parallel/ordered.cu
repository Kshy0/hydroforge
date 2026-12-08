// LICENSE HEADER MANAGED BY add-license-header
// Copyright (c) 2025 Shengyu Kang (Wuhan University)
// Licensed under the Apache License, Version 2.0
// http://www.apache.org/licenses/LICENSE-2.0
//

// Order-preserving integer keys of floats, in place, around an NCCL minimum
// or maximum (hydroforge.parallel.ordered, hydroforge.kernels.reduce): a bit
// pattern with its magnitude bits flipped when the sign is set orders as the
// float does, and a NaN becomes the smallest key of a minimum or the largest
// of a maximum, so NCCL's exact integer reduction lets it win. Decoding the
// winning key restores the winning value bit for bit; a NaN key decodes to a
// NaN. One launch encodes, one decodes.

template <typename T> struct hf_ordered_bits;
template <> struct hf_ordered_bits<double> {
    typedef int64_t type;
    static __device__ __forceinline__ int64_t magnitude() { return 0x7FFFFFFFFFFFFFFFll; }
    static __device__ __forceinline__ int64_t infinity() { return 0x7FF0000000000000ll; }
};
template <> struct hf_ordered_bits<float> {
    typedef int32_t type;
    static __device__ __forceinline__ int32_t magnitude() { return 0x7FFFFFFF; }
    static __device__ __forceinline__ int32_t infinity() { return 0x7F800000; }
};

// OP: 0 minimum, 1 maximum. DECODE: 0 floats to keys, 1 keys to floats.
template <typename T, int OP, int DECODE>
__global__ void hf_ordered_keys(T* values, int64_t numel) {
    typedef hf_ordered_bits<T> Bits;
    typedef typename Bits::type I;
    I* bits = reinterpret_cast<I*>(values);
    const I magnitude = Bits::magnitude();
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < numel;
         i += stride) {
        const I b = bits[i];
        // Arithmetic shift: all ones for a set sign bit, else zero.
        const I flipped = b ^ ((b >> (8 * sizeof(I) - 1)) & magnitude);
        if (DECODE) {
            bits[i] = flipped;
        } else {
            // A NaN, read from the bits: maximal exponent, nonzero mantissa.
            const bool nan = (b & magnitude) > Bits::infinity();
            bits[i] = nan ? (OP == 0 ? I(~magnitude) : magnitude) : flipped;
        }
    }
}
